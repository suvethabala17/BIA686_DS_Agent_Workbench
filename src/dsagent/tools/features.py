"""Feature engineering as a declarative DSL: a ``FeatureSpec`` of ALLOWED transforms only. No arbitrary code.

An agent (or a person) writes a ``FeatureSpec``; deterministic code turns it into an sklearn pipeline.
Anything outside this vocabulary is rejected by Pydantic (unknown ``op``, unknown field) or by
``validate_feature_spec`` (unknown column, wrong column type, conflicting steps).

Leakage safety: every *fitted* step (imputers, scalers, one-hot categories, target encoding) lives inside the
sklearn ``Pipeline``, so cross-validation refits it on each training fold. The stateless steps (log, ratio,
interaction, datetime parts, drop) learn nothing from data, so they cannot leak. Target encoding uses
sklearn's ``TargetEncoder``, which cross-fits internally during ``fit`` (a row's own target is never used to
encode that row).

Allowed ops: drop, impute, scale, onehot, target_encode, datetime_parts, log, ratio, interaction.

Defaults (``auto_default=True``): numeric -> median impute; boolean -> 0/1 then median impute; datetime ->
year/month/dayofweek; categorical -> one-hot when it has <= 20 levels, else target encoding; text and
id-like columns -> excluded (reported as skipped). Scaling is off unless asked for (trees don't need it); the
linear model family turns it on.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import polars as pl
from pydantic import Field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, tool
from dsagent.core.state import ColumnMeta
from dsagent.tools.common import Row

logger = logging.getLogger("dsagent.tools.features")

MAX_ONEHOT_LEVELS = 20
DatetimePart = Literal["year", "month", "day", "dayofweek", "hour", "dayofyear"]
DEFAULT_DATETIME_PARTS: tuple[str, ...] = ("year", "month", "dayofweek")


# ---- the DSL ------------------------------------------------------------------------------------------
class DropOp(Row):
    op: Literal["drop"] = "drop"
    columns: list[str] = Field(min_length=1)


class ImputeOp(Row):
    op: Literal["impute"] = "impute"
    columns: list[str] = Field(min_length=1)
    strategy: Literal["median", "mean", "most_frequent", "constant"] = "median"
    fill_value: float | str | None = None  # used by "constant" only


class ScaleOp(Row):
    op: Literal["scale"] = "scale"
    columns: list[str] = Field(min_length=1)
    method: Literal["standard", "robust", "minmax"] = "standard"


class OneHotOp(Row):
    op: Literal["onehot"] = "onehot"
    columns: list[str] = Field(min_length=1)
    max_categories: int = Field(MAX_ONEHOT_LEVELS, ge=2, le=100)  # rarer levels are pooled into "infrequent"


class TargetEncodeOp(Row):
    op: Literal["target_encode"] = "target_encode"
    columns: list[str] = Field(min_length=1)
    smooth: float | Literal["auto"] = "auto"


class DatetimePartsOp(Row):
    op: Literal["datetime_parts"] = "datetime_parts"
    columns: list[str] = Field(min_length=1)
    parts: list[DatetimePart] = Field(default_factory=lambda: list(DEFAULT_DATETIME_PARTS), min_length=1)


class LogOp(Row):
    """``log1p(max(x, 0))`` in place (stateless)."""

    op: Literal["log"] = "log"
    columns: list[str] = Field(min_length=1)


class RatioOp(Row):
    """New column ``numerator / denominator`` (NaN where the denominator is 0)."""

    op: Literal["ratio"] = "ratio"
    numerator: str
    denominator: str
    name: str | None = None  # default: <numerator>_per_<denominator>


class InteractionOp(Row):
    """New column: the product of two or more numeric columns."""

    op: Literal["interaction"] = "interaction"
    columns: list[str] = Field(min_length=2)
    name: str | None = None  # default: a_x_b


FeatureOp = Annotated[
    DropOp
    | ImputeOp
    | ScaleOp
    | OneHotOp
    | TargetEncodeOp
    | DatetimePartsOp
    | LogOp
    | RatioOp
    | InteractionOp,
    Field(discriminator="op"),
]


class FeatureSpec(Row):
    """A declarative feature set. ``steps`` may be empty: ``auto_default`` then applies the defaults."""

    steps: list[FeatureOp] = Field(default_factory=list)
    auto_default: bool = True  # False: ONLY columns named by a step (or derived by one) are used
    description: str = ""

    @property
    def spec_id(self) -> str:
        """Short stable hash of the spec (ignores the free-text description)."""
        payload = self.model_dump_json(exclude={"description"})
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


class FeatureSpecError(ValueError):
    """The spec is not valid for this dataset. ``errors`` lists every problem found."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


# ---- pandas boundary ----------------------------------------------------------------------------------
TRUE_TOKENS = frozenset({"true", "yes", "y", "t", "1", "1.0"})
FALSE_TOKENS = frozenset({"false", "no", "n", "f", "0", "0.0"})


def bool_strings_to_float(s: pl.Series) -> np.ndarray:
    """``Yes``/``No``, ``true``/``false``, ``Y``/``N``, ``1``/``0`` text -> 1.0 / 0.0; anything else -> NaN.
    (Real data: Telco churn stores every flag as Yes/No text; a plain float cast crashed.)"""
    low = s.cast(pl.String).str.strip_chars().str.to_lowercase()
    out = (
        pl.DataFrame({"v": low})
        .select(
            pl.when(pl.col("v").is_in(list(TRUE_TOKENS)))
            .then(1.0)
            .when(pl.col("v").is_in(list(FALSE_TOKENS)))
            .then(0.0)
            .otherwise(None)
            .cast(pl.Float64)
        )
        .to_series()
    )
    return out.to_numpy().astype(float)


def to_model_frame(df: pl.DataFrame, names: list[str], types: dict[str, str]) -> pd.DataFrame:
    """Polars -> pandas at the sklearn boundary: numeric/bool -> float64 (NaN), datetime -> datetime64,
    everything else -> object strings with NaN for missing."""
    data: dict[str, np.ndarray] = {}
    for n in names:
        s = df[n]
        t = types.get(n, "unknown")
        if t == "datetime" or s.dtype in (pl.Date, pl.Datetime):
            data[n] = s.cast(pl.Datetime("us")).to_numpy()
        elif t == "boolean" and s.dtype in (pl.String, pl.Categorical):
            data[n] = bool_strings_to_float(s)
        elif t in ("numeric", "boolean") or s.dtype.is_numeric() or s.dtype == pl.Boolean:
            data[n] = s.cast(pl.Float64).to_numpy().astype(float)
        else:
            arr = np.array(s.cast(pl.String).to_list(), dtype=object)
            arr[s.is_null().to_numpy()] = np.nan
            data[n] = arr
    return pd.DataFrame(data)


# ---- stateless derived columns ------------------------------------------------------------------------
class DerivedColumns(BaseEstimator, TransformerMixin):
    """Stateless step: log, ratio, interaction, datetime parts, then drop. Learns nothing, so it cannot
    leak."""

    def __init__(
        self,
        log: tuple[str, ...] = (),
        ratios: tuple[tuple[str, str, str], ...] = (),  # (new_name, numerator, denominator)
        interactions: tuple[tuple[str, tuple[str, ...]], ...] = (),  # (new_name, columns)
        datetime_parts: tuple[tuple[str, tuple[str, ...]], ...] = (),  # (column, parts)
        drop: tuple[str, ...] = (),
    ) -> None:
        self.log = log
        self.ratios = ratios
        self.interactions = interactions
        self.datetime_parts = datetime_parts
        self.drop = drop

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # ratios and interactions read the ORIGINAL columns; log is applied afterwards, in place
        for new, num, den in self.ratios:
            n, d = X[num].to_numpy(dtype=float), X[den].to_numpy(dtype=float)
            r = np.full(len(X), np.nan)
            np.divide(n, d, out=r, where=(d != 0) & np.isfinite(d))
            r[~np.isfinite(r)] = np.nan
            X[new] = r
        for new, cols in self.interactions:
            prod = np.ones(len(X))
            for c in cols:
                prod = prod * X[c].to_numpy(dtype=float)
            X[new] = prod
        for c in self.log:
            X[c] = np.log1p(np.clip(X[c].to_numpy(dtype=float), 0.0, None))
        for col, parts in self.datetime_parts:
            ts = pd.to_datetime(X[col], errors="coerce")
            for p in parts:
                attr = {"dayofweek": "day_of_week", "dayofyear": "day_of_year"}.get(p, p)
                X[f"{col}_{p}"] = np.asarray(getattr(ts.dt, attr), dtype=float)
            X = X.drop(columns=[col])
        return X.drop(columns=list(self.drop), errors="ignore")


# ---- resolving a spec against a dataset ---------------------------------------------------------------
@dataclass
class Resolved:
    """What a spec means for one dataset: which columns go through which treatment."""

    derive: DerivedColumns
    numeric: list[tuple[str, str, float | str | None, str | None]] = field(default_factory=list)
    # (column, impute strategy, fill value, scaler name or None)
    onehot: list[tuple[str, int]] = field(default_factory=list)  # (column, max_categories)
    target_encoded: list[tuple[str, float | str]] = field(default_factory=list)
    derived_columns: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (column, reason)
    input_columns: list[str] = field(default_factory=list)  # raw columns the pipeline reads


def _resolve(
    spec: FeatureSpec,
    columns: list[ColumnMeta],
    target: str | None,
    scale_numeric: bool,
) -> Resolved:
    meta = {c.name: c for c in columns}
    errors: list[str] = []

    def known(col: str, op: str) -> bool:
        if col == target:
            errors.append(f"{op}: '{col}' is the target; features may not use it.")
            return False
        if col not in meta:
            errors.append(f"{op}: unknown column '{col}'.")
            return False
        return True

    def sem(col: str) -> str:
        return meta[col].semantic_type

    drops: list[str] = []
    logs: list[str] = []
    ratios: list[tuple[str, str, str]] = []
    inters: list[tuple[str, tuple[str, ...]]] = []
    dt_parts: dict[str, tuple[str, ...]] = {}
    imputes: dict[str, tuple[str, float | str | None]] = {}
    scales: dict[str, str] = {}
    onehots: dict[str, int] = {}
    tencs: dict[str, float | str] = {}
    derived_numeric: list[str] = []
    mentioned: list[str] = []

    def once(store: dict, col: str, op: str) -> bool:
        if col in store:
            errors.append(f"{op}: '{col}' appears in more than one {op} step.")
            return False
        return True

    def taken(name: str) -> bool:
        return name in meta or name in derived_numeric

    for step in spec.steps:
        if isinstance(step, DropOp):
            for c in step.columns:
                if c == target:
                    errors.append("drop: the target cannot be dropped (it is never a feature anyway).")
                elif c not in meta:
                    errors.append(f"drop: unknown column '{c}'.")
                elif c not in drops:
                    drops.append(c)
        elif isinstance(step, LogOp):
            for c in step.columns:
                if known(c, "log") and sem(c) != "numeric":
                    errors.append(f"log: '{c}' is {sem(c)}, not numeric.")
                elif c in meta and c != target:
                    logs.append(c)
                    mentioned.append(c)
        elif isinstance(step, RatioOp):
            name = step.name or f"{step.numerator}_per_{step.denominator}"
            ok = known(step.numerator, "ratio") & known(step.denominator, "ratio")
            for c in (step.numerator, step.denominator):
                if c in meta and sem(c) != "numeric":
                    errors.append(f"ratio: '{c}' is {sem(c)}, not numeric.")
                    ok = False
            if taken(name):
                errors.append(f"ratio: the new column name '{name}' already exists.")
                ok = False
            if ok:
                ratios.append((name, step.numerator, step.denominator))
                derived_numeric.append(name)
                mentioned += [step.numerator, step.denominator]
        elif isinstance(step, InteractionOp):
            name = step.name or "_x_".join(step.columns)
            ok = all([known(c, "interaction") for c in step.columns])
            for c in step.columns:  # yes/no flags reach the model as 0/1, so their products are fine
                if c in meta and sem(c) not in ("numeric", "boolean"):
                    errors.append(f"interaction: '{c}' is {sem(c)}, not numeric or boolean.")
                    ok = False
            if taken(name):
                errors.append(f"interaction: the new column name '{name}' already exists.")
                ok = False
            if ok:
                inters.append((name, tuple(step.columns)))
                derived_numeric.append(name)
                mentioned += step.columns
        elif isinstance(step, DatetimePartsOp):
            for c in step.columns:
                if known(c, "datetime_parts"):
                    if sem(c) != "datetime":
                        errors.append(f"datetime_parts: '{c}' is {sem(c)}, not datetime.")
                    elif once(dt_parts, c, "datetime_parts"):
                        dt_parts[c] = tuple(dict.fromkeys(step.parts))
                        mentioned.append(c)
        elif isinstance(step, ImputeOp):
            if step.strategy == "constant" and step.fill_value is None:
                errors.append("impute: strategy 'constant' needs fill_value.")
            for c in step.columns:
                if c in derived_numeric:  # a ratio/interaction defined by an earlier step
                    if once(imputes, c, "impute"):
                        imputes[c] = (step.strategy, step.fill_value)
                elif known(c, "impute"):
                    if sem(c) not in ("numeric", "boolean"):
                        errors.append(f"impute: '{c}' is {sem(c)}; imputing is for numeric columns.")
                    elif once(imputes, c, "impute"):
                        imputes[c] = (step.strategy, step.fill_value)
                        mentioned.append(c)
        elif isinstance(step, ScaleOp):
            for c in step.columns:
                if c in derived_numeric:
                    if once(scales, c, "scale"):
                        scales[c] = step.method
                elif known(c, "scale"):
                    if sem(c) not in ("numeric", "boolean"):
                        errors.append(f"scale: '{c}' is {sem(c)}, not numeric.")
                    elif once(scales, c, "scale"):
                        scales[c] = step.method
                        mentioned.append(c)
        elif isinstance(step, OneHotOp):
            for c in step.columns:
                if known(c, "onehot"):
                    if sem(c) in ("numeric", "datetime", "boolean"):
                        errors.append(f"onehot: '{c}' is {sem(c)}; one-hot is for categorical columns.")
                    elif once(onehots, c, "onehot"):
                        onehots[c] = step.max_categories
                        mentioned.append(c)
        elif isinstance(step, TargetEncodeOp):
            if target is None:
                errors.append("target_encode: needs a target column.")
            for c in step.columns:
                if known(c, "target_encode"):
                    if sem(c) in ("numeric", "datetime", "boolean"):
                        errors.append(f"target_encode: '{c}' is {sem(c)}; it is for categorical columns.")
                    elif once(tencs, c, "target_encode"):
                        tencs[c] = step.smooth
                        mentioned.append(c)

    for c in set(onehots) & set(tencs):
        errors.append(f"'{c}' is both one-hot and target encoded; choose one.")
    for c in mentioned:
        if c in drops and c not in {n for r in ratios for n in r[1:]} | {x for _, cs in inters for x in cs}:
            errors.append(f"'{c}' is dropped but also used by another step.")
    if errors:
        raise FeatureSpecError(list(dict.fromkeys(errors)))

    # ---- decide each remaining column's treatment ----
    explicit = set(mentioned) | set(onehots) | set(tencs)
    res = Resolved(derive=DerivedColumns())
    numeric_cols: list[str] = []
    for c in columns:
        n = c.name
        if n == target or n in drops:
            continue
        if not spec.auto_default and n not in explicit:
            res.skipped.append((n, "not named by any step (auto_default is off)"))
            continue
        t = c.semantic_type
        if n in onehots or n in tencs:
            continue
        if t in ("numeric", "boolean"):
            numeric_cols.append(n)
        elif t == "datetime":
            dt_parts.setdefault(n, DEFAULT_DATETIME_PARTS)
        elif t == "categorical":
            if c.n_unique <= MAX_ONEHOT_LEVELS or target is None:
                onehots[n] = MAX_ONEHOT_LEVELS
            else:
                tencs[n] = "auto"
        else:  # text, id_like, unknown
            res.skipped.append(
                (n, f"{t} columns are excluded unless a one-hot/target_encode step names them")
            )
    res.dropped = list(drops)

    for col, parts in dt_parts.items():
        derived_numeric += [f"{col}_{p}" for p in parts]
    numeric_cols += derived_numeric
    for col in numeric_cols:
        strat, fill = imputes.get(col, ("median", None))
        scaler = scales.get(col) or ("standard" if scale_numeric else None)
        res.numeric.append((col, strat, fill, scaler))
    res.onehot = list(onehots.items())
    res.target_encoded = list(tencs.items())
    res.derived_columns = [r[0] for r in ratios] + [i[0] for i in inters]
    for col, parts in dt_parts.items():
        res.derived_columns += [f"{col}_{p}" for p in parts]
    res.derive = DerivedColumns(
        log=tuple(logs),
        ratios=tuple(ratios),
        interactions=tuple(inters),
        datetime_parts=tuple(dt_parts.items()),
        drop=tuple(drops),
    )
    raw = {c.name for c in columns} - {target}
    used = {n for n, *_ in res.numeric if n in raw}
    used |= {c for c, _ in res.onehot} | {c for c, _ in res.target_encoded} | set(dt_parts)
    used |= {n for r in ratios for n in r[1:]} | {x for _, cs in inters for x in cs}
    used |= {c for c in imputes if c in raw}
    res.input_columns = [c.name for c in columns if c.name in used]
    # imputing a derived column that was never created (e.g. impute on a column dropped later) is caught above
    return res


_SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def make_pipeline(
    spec: FeatureSpec,
    columns: list[ColumnMeta],
    target: str | None,
    *,
    scale_numeric: bool = False,
    seed: int = 42,
) -> tuple[Pipeline, Resolved]:
    """Build the (unfitted) sklearn feature pipeline for ``spec`` plus a description of what it does.

    ``scale_numeric`` standardizes numeric columns that the spec does not scale itself (linear models need
    it).
    Raises ``FeatureSpecError`` when the spec does not fit the dataset.
    """
    res = _resolve(spec, columns, target, scale_numeric)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    groups: dict[tuple[str, float | str | None, str | None], list[str]] = {}
    for col, strat, fill, scaler in res.numeric:
        groups.setdefault((strat, fill, scaler), []).append(col)
    for i, ((strat, fill, scaler), cols) in enumerate(groups.items()):
        steps: list[tuple[str, BaseEstimator]] = [
            (
                "impute",
                SimpleImputer(
                    strategy=strat,
                    fill_value=fill if strat == "constant" else None,
                    keep_empty_features=True,
                ),
            )
        ]
        if scaler:
            steps.append(("scale", _SCALERS[scaler]()))
        transformers.append((f"num{i}", Pipeline(steps), cols))

    by_k: dict[int, list[str]] = {}
    for col, k in res.onehot:
        by_k.setdefault(k, []).append(col)
    for k, cols in by_k.items():
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=k, sparse_output=False)
        transformers.append((f"onehot{k}", Pipeline([("onehot", enc)]), cols))
    by_s: dict[float | str, list[str]] = {}
    for col, smooth in res.target_encoded:
        by_s.setdefault(smooth, []).append(col)
    for i, (smooth, cols) in enumerate(by_s.items()):
        # sklearn cross-fits inside fit_transform (a row never encodes itself); the seeded KFold makes it
        # repeatable
        enc = TargetEncoder(smooth=smooth, cv=KFold(5, shuffle=True, random_state=seed))
        transformers.append((f"target_enc{i}", Pipeline([("target_encode", enc)]), cols))

    if not transformers:
        raise FeatureSpecError(["The spec leaves no feature columns."])
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("derive", res.derive), ("columns", ct)]), res


def feature_names(pipe: Pipeline) -> list[str]:
    """Output feature names of a FITTED pipeline from ``make_pipeline``."""
    return [str(n) for n in pipe.named_steps["columns"].get_feature_names_out()]


def spec_input_columns(spec: FeatureSpec, columns: list[ColumnMeta], target: str | None) -> list[str]:
    """The RAW dataset columns a spec reads (what the pipeline would take as input). Raises
    ``FeatureSpecError`` when the spec does not fit the dataset. Pure: nothing is fitted."""
    return list(_resolve(spec, columns, target, scale_numeric=False).input_columns)


def with_exclusions(spec: FeatureSpec, excluded: list[str]) -> FeatureSpec:
    """``spec`` plus a ``drop`` step for every excluded column it does not already drop (idempotent).

    This is how the Principal's exclusion decisions reach every FeatureSpec: code adds the drop, the agent
    never has to remember it. Whether the spec still READS an excluded column through another step (a ratio
    or interaction) is checked separately with ``spec_input_columns``."""
    already = {c for s in spec.steps if isinstance(s, DropOp) for c in s.columns}
    missing = [c for c in dict.fromkeys(excluded) if c not in already]
    if not missing:
        return spec
    return spec.model_copy(update={"steps": [*spec.steps, DropOp(columns=missing)]})


# ---- tool: validate_feature_spec ----------------------------------------------------------------------
class ValidateSpecInput(ToolInput):
    spec: FeatureSpec


class ValidateSpecOutput(ToolOutput):
    valid: bool
    spec_id: str
    errors: list[str] = Field(default_factory=list)
    n_input_columns: int = 0
    skipped: list[str] = Field(default_factory=list)


@tool()
def validate_feature_spec(ctx: ToolContext, inp: ValidateSpecInput) -> ValidateSpecOutput:
    """Check a FeatureSpec against the dataset: known columns, column types, conflicts, target use.

    Never raises for a bad spec; it returns ``valid=False`` and every error found.
    """
    try:
        _, res = make_pipeline(inp.spec, ctx.columns, ctx.target, seed=ctx.seed)
    except FeatureSpecError as exc:
        return ValidateSpecOutput(
            summary=f"Invalid FeatureSpec ({len(exc.errors)} problem(s)): " + "; ".join(exc.errors[:3]),
            valid=False,
            spec_id=inp.spec.spec_id,
            errors=exc.errors,
        )
    return ValidateSpecOutput(
        summary=f"FeatureSpec {inp.spec.spec_id} is valid: reads {len(res.input_columns)} columns, "
        f"{len(res.skipped)} skipped.",
        valid=True,
        spec_id=inp.spec.spec_id,
        n_input_columns=len(res.input_columns),
        skipped=[f"{c}: {why}" for c, why in res.skipped],
    )


# ---- tool: build_pipeline -----------------------------------------------------------------------------
class SkippedColumn(Row):
    column: str
    reason: str


class BuildPipelineInput(ToolInput):
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    scale_numeric: bool = Field(False, description="Standardize numeric columns the spec does not scale.")
    max_fit_rows: int = Field(5000, ge=100, description="Rows used to fit once, only to list output names.")


class BuildPipelineOutput(ToolOutput):
    spec_id: str
    n_features_in: int
    n_features_out: int
    feature_names: list[str]  # capped at 200
    numeric_columns: list[str]
    onehot_columns: list[str]
    target_encoded_columns: list[str]
    derived_columns: list[str]
    dropped_columns: list[str]
    skipped: list[SkippedColumn]
    fitted_inside_cv_fold: list[str]


@tool()
def build_pipeline(ctx: ToolContext, inp: BuildPipelineInput) -> BuildPipelineOutput:
    """Describe the sklearn pipeline a FeatureSpec produces, and the feature names it outputs.

    The pipeline is fitted once on (a sample of) the TRAIN split only to learn output names; every
    model-training
    tool refits a fresh copy inside each CV fold, so no fitted step ever sees validation or test rows.
    """
    ctx.require_train("build_pipeline")
    target = ctx.target
    pipe, res = make_pipeline(inp.spec, ctx.columns, target, scale_numeric=inp.scale_numeric, seed=ctx.seed)
    n = min(ctx.df.height, inp.max_fit_rows)
    df = ctx.df.head(n)
    types = {c.name: c.semantic_type for c in ctx.columns}
    X = to_model_frame(df, [c.name for c in ctx.columns if c.name != target], types)
    y = None
    if target is not None:
        y = (
            df[target].cast(pl.String).to_numpy()
            if ctx.task_type in ("binary", "multiclass")
            else df[target].cast(pl.Float64).to_numpy()
        )
    pipe.fit(X, y)
    names = feature_names(pipe)
    fitted = [
        name
        for name, used in (
            ("impute", bool(res.numeric)),
            ("scale", any(s for *_, s in res.numeric)),
            ("onehot", bool(res.onehot)),
            ("target_encode", bool(res.target_encoded)),
        )
        if used
    ]
    return BuildPipelineOutput(
        summary=f"Pipeline for spec {inp.spec.spec_id}: {len(res.input_columns)} input columns -> "
        f"{len(names)} features ({len(res.numeric)} numeric, {len(res.onehot)} one-hot, "
        f"{len(res.target_encoded)} target-encoded); {len(res.skipped)} column(s) skipped.",
        spec_id=inp.spec.spec_id,
        n_features_in=len(res.input_columns),
        n_features_out=len(names),
        feature_names=names[:200],
        numeric_columns=[c for c, *_ in res.numeric],
        onehot_columns=[c for c, _ in res.onehot],
        target_encoded_columns=[c for c, _ in res.target_encoded],
        derived_columns=res.derived_columns,
        dropped_columns=res.dropped,
        skipped=[SkippedColumn(column=c, reason=r) for c, r in res.skipped],
        fitted_inside_cv_fold=fitted,
    )


# ---- tool: drop_columns -------------------------------------------------------------------------------
class DropColumnsInput(ToolInput):
    columns: list[str] = Field(min_length=1)
    spec: FeatureSpec = Field(default_factory=FeatureSpec, description="The spec to extend (default: empty).")


class DropColumnsOutput(ToolOutput):
    spec: FeatureSpec
    dropped: list[str]


@tool()
def drop_columns(ctx: ToolContext, inp: DropColumnsInput) -> DropColumnsOutput:
    """Return a new FeatureSpec that also drops ``columns`` (e.g. a leaky column the audit flagged).

    The data itself is never modified; dropping happens inside the pipeline. The target cannot be dropped.
    """
    names = {c.name for c in ctx.columns}
    bad = [c for c in inp.columns if c not in names]
    if bad:
        raise ValueError(f"Unknown column(s): {bad}")
    if ctx.target in inp.columns:
        raise ValueError("The target column cannot be dropped.")
    already = {c for s in inp.spec.steps if isinstance(s, DropOp) for c in s.columns}
    new = [c for c in dict.fromkeys(inp.columns) if c not in already]
    steps = list(inp.spec.steps) + ([DropOp(columns=new)] if new else [])
    spec = inp.spec.model_copy(update={"steps": steps})
    return DropColumnsOutput(
        summary=f"Spec {spec.spec_id} now drops: {', '.join(new) if new else '(nothing new)'}.",
        spec=spec,
        dropped=new,
    )


# ---- tool: evaluate_feature_set_cv --------------------------------------------------------------------
class EvalFeatureSetInput(ToolInput):
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    compare_to: FeatureSpec | None = Field(
        None, description="Optional second spec, scored on the same folds."
    )
    family: Literal["linear", "random_forest", "lightgbm", "xgboost"] = "lightgbm"
    params: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    metric: str | None = None
    folds: int | None = Field(None, ge=2, le=10)
    seed: int | None = None


class FeatureSetScore(Row):
    spec_id: str
    n_features_out: int
    mean: float | None
    std: float | None


class EvalFeatureSetOutput(ToolOutput):
    metric: str
    higher_is_better: bool
    family: str
    folds: int
    scheme: str
    scored: FeatureSetScore
    compared: FeatureSetScore | None = None
    delta: float | None = None  # scored - compared; positive = better when higher_is_better, else worse
    se: float | None = None  # one standard error of the difference: max(std_a, std_b) / sqrt(folds)
    gain: float | None = None  # improvement of `scored` over `compared` in metric units (positive = better)
    beats_compared: bool | None = None  # True only when the gain is positive AND larger than one SE
    verdict: str | None = None


@tool()
def evaluate_feature_set_cv(ctx: ToolContext, inp: EvalFeatureSetInput) -> EvalFeatureSetOutput:
    """Cross-validate one reference model on a feature set (TRAIN only); optionally compare two specs.

    Both specs are scored on identical folds. The verdict says whether the difference exceeds one fold-to-fold
    standard error of the better spec, in plain words.
    """
    from dsagent.tools import modeling as M  # lazy: modeling imports this module

    ctx.require_train("evaluate_feature_set_cv")
    prep = M.prepare(ctx, inp.metric, inp.folds, inp.seed)
    a = M.cross_validate(prep, inp.family, inp.params, inp.spec)
    scored = FeatureSetScore(
        spec_id=inp.spec.spec_id, n_features_out=a.n_features_out, mean=a.mean, std=a.std
    )
    b_score = delta = verdict = se = gain = beats = None
    if inp.compare_to is not None:
        b = M.cross_validate(prep, inp.family, inp.params, inp.compare_to)
        b_score = FeatureSetScore(
            spec_id=inp.compare_to.spec_id, n_features_out=b.n_features_out, mean=b.mean, std=b.std
        )
        delta = a.mean - b.mean
        se = max(a.std, b.std) / np.sqrt(len(a.fold_scores))
        gain = delta if prep.higher_is_better else -delta
        beats = bool(gain > 0 and abs(delta) > se)
        verdict = f"Spec {inp.spec.spec_id} is {'better' if gain > 0 else 'worse'} by {abs(delta):.4g} " + (
            f"(more than one standard error, {se:.4g})."
            if abs(delta) > se
            else f"(within one standard error, {se:.4g}: no clear difference)."
        )
    return EvalFeatureSetOutput(
        summary=f"{prep.metric} of spec {inp.spec.spec_id} with {inp.family}: {a.mean:.4f} +/- {a.std:.4f} "
        f"over {len(a.fold_scores)} folds." + (f" {verdict}" if verdict else ""),
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        family=inp.family,
        folds=len(a.fold_scores),
        scheme=prep.plan.scheme,
        scored=scored,
        compared=b_score,
        delta=delta,
        se=None if se is None else float(se),
        gain=None if gain is None else float(gain),
        beats_compared=beats,
        verdict=verdict,
    )
