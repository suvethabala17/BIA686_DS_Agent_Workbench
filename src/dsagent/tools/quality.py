"""Quality & leakage tools: find problems before modeling. Deterministic, no LLM, train data only.

Every tool returns an ``IssueOutput``: a short ``summary`` for agents, a list of ``Issue``
objects (machine-readable
``kind``, ``columns``, ``severity``) and tool-specific detail rows for the UI. Severity is "critical" only for
measured, near-certain problems; name heuristics are labeled ``confidence="possible"`` and cap at "medium".
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
from pydantic import Field
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsagent.core.context import ToolContext
from dsagent.core.loading import name_is_idish, name_tokens, numeric_like_fraction
from dsagent.core.outputs import ToolInput, finite, tool
from dsagent.core.state import Severity
from dsagent.tools.common import (
    Issue,
    IssueOutput,
    Row,
    encode_column,
    encode_target,
    sample_rows,
    top_columns,
)


def _summ(name: str, issues: list[Issue], clean: str) -> str:
    if not issues:
        return f"{name}: {clean}"
    worst = max(
        issues, key=lambda i: {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}[i.severity]
    )
    cols = top_columns(issues) or "dataset-level"
    return f"{name}: {len(issues)} issue(s), worst severity {worst.severity} ({cols})."


# ======================================================================================================
# duplicates
# ======================================================================================================


class DuplicatesInput(ToolInput):
    exclude_columns: list[str] = Field(
        default_factory=list, description="Ignore these columns when comparing rows."
    )


class DuplicatesOutput(IssueOutput):
    n_rows: int
    n_duplicate_rows: int  # extra copies beyond the first of each group
    pct_duplicate: float
    n_duplicate_groups: int
    n_conflicting_target_groups: int | None = None


@tool()
def duplicates(ctx: ToolContext, inp: DuplicatesInput) -> DuplicatesOutput:
    """Exact duplicate rows, and duplicate feature rows that carry different target values."""
    df = ctx.df
    cols = [c for c in df.columns if c not in set(inp.exclude_columns)]
    sub = df.select(cols)
    n = sub.height
    n_unique = sub.unique().height
    n_dup = n - n_unique
    n_groups = sub.filter(sub.is_duplicated()).unique().height
    pct = n_dup / max(n, 1)
    issues: list[Issue] = []
    if n_dup:
        sev: Severity = "high" if pct >= 0.05 else "medium" if pct >= 0.01 else "low"
        issues.append(
            Issue(
                kind="duplicate_rows",
                severity=sev,
                message=(
                    f"{n_dup} rows ({pct:.1%}) are exact copies of another row; "
                    "they inflate CV scores and can leak across folds."
                ),
                metrics={"n_duplicate_rows": n_dup, "pct_duplicate": round(pct, 5)},
            )
        )
    conflicts = None
    if ctx.target and ctx.target in cols:
        feats = [c for c in cols if c != ctx.target]
        if feats:
            g = df.group_by(feats).agg(pl.len().alias("_n"), pl.col(ctx.target).n_unique().alias("_k"))
            conflicts = g.filter((pl.col("_n") > 1) & (pl.col("_k") > 1)).height
            if conflicts:
                issues.append(
                    Issue(
                        kind="conflicting_duplicates",
                        columns=[ctx.target],
                        severity="medium",
                        message=(
                            f"{conflicts} groups of identical feature rows have "
                            "different target values (label noise)."
                        ),
                        metrics={"n_groups": conflicts},
                    )
                )
    return DuplicatesOutput(
        summary=_summ("duplicates", issues, "no duplicate rows.")
        if not n_dup
        else f"duplicates: {n_dup} duplicate rows ({pct:.1%}) in {n_groups} groups.",
        issues=issues,
        n_rows=n,
        n_duplicate_rows=n_dup,
        pct_duplicate=round(pct, 6),
        n_duplicate_groups=n_groups,
        n_conflicting_target_groups=conflicts,
    )


# ======================================================================================================
# constant_and_near_constant
# ======================================================================================================


class ConstantRow(Row):
    column: str
    kind: str  # "constant" | "near_constant"
    top_value: str | None
    top_share: float
    n_unique: int


class ConstantInput(ToolInput):
    near_constant_share: float = Field(0.99, gt=0.5, le=1.0)


class ConstantOutput(IssueOutput):
    rows: list[ConstantRow] = Field(default_factory=list)


@tool()
def constant_and_near_constant(ctx: ToolContext, inp: ConstantInput) -> ConstantOutput:
    """Columns with a single value, or where one value covers at least ``near_constant_share`` of rows."""
    df, n = ctx.df, ctx.df.height
    rows: list[ConstantRow] = []
    issues: list[Issue] = []
    for name in df.columns:
        if name == ctx.target:
            continue
        s = df[name]
        k = int(s.drop_nulls().n_unique())
        vc = s.cast(pl.String).value_counts(sort=True)
        top_val, top_cnt = vc[vc.columns[0]][0], int(vc[vc.columns[1]][0])
        share = top_cnt / max(n, 1)
        if k <= 1 and s.null_count() in (0, n):
            kind = "constant"
        elif share >= inp.near_constant_share:
            kind = "near_constant"
        else:
            continue
        rows.append(
            ConstantRow(
                column=name,
                kind=kind,
                top_value=None if top_val is None else str(top_val)[:30],
                top_share=round(share, 5),
                n_unique=k,
            )
        )
        issues.append(
            Issue(
                kind=kind + "_column",
                columns=[name],
                severity="medium" if kind == "constant" else "low",
                message=(
                    f"'{name}' is {'constant' if kind == 'constant' else f'{share:.1%} one value'}; "
                    "it carries no signal."
                ),
                metrics={"top_share": round(share, 5), "n_unique": k},
            )
        )
    names = ", ".join(r.column for r in rows[:6])
    return ConstantOutput(
        summary=f"constant_and_near_constant: {len(rows)} column(s) ({names})."
        if rows
        else "constant_and_near_constant: none found.",
        issues=issues,
        rows=rows,
    )


# ======================================================================================================
# id_like_columns
# ======================================================================================================


class IdRow(Row):
    column: str
    dtype: str
    unique_ratio: float
    reasons: list[str]


class IdLikeInput(ToolInput):
    min_unique_ratio: float = Field(0.95, gt=0.5, le=1.0)


class IdLikeOutput(IssueOutput):
    rows: list[IdRow] = Field(default_factory=list)


@tool()
def id_like_columns(ctx: ToolContext, inp: IdLikeInput) -> IdLikeOutput:
    """Identifier-like columns, even numeric ones.

    Flags near-unique values plus an id-style name or a dense counter.
    """
    rows: list[IdRow] = []
    issues: list[Issue] = []
    for meta in ctx.columns:
        if meta.name == ctx.target:
            continue
        s = ctx.df[meta.name].drop_nulls()
        if s.len() < 20:
            continue
        ratio = s.n_unique() / s.len()
        reasons: list[str] = []
        if meta.semantic_type == "id_like":
            reasons.append("schema inference marked it id_like")
        if name_is_idish(meta.name) and ratio >= inp.min_unique_ratio:
            reasons.append("id-style name and near-unique values")
        if reasons:
            if s.dtype.is_integer() and ratio >= inp.min_unique_ratio:
                reasons.append("integer values that look like numbers but are identifiers")
            rows.append(
                IdRow(column=meta.name, dtype=meta.dtype, unique_ratio=round(ratio, 5), reasons=reasons)
            )
            issues.append(
                Issue(
                    kind="id_like_column",
                    columns=[meta.name],
                    severity="medium",
                    message=(
                        f"'{meta.name}' behaves like an identifier ({ratio:.1%} unique); "
                        "exclude it from features."
                    ),
                    metrics={"unique_ratio": round(ratio, 5)},
                )
            )
    return IdLikeOutput(
        summary=f"id_like_columns: {', '.join(r.column for r in rows)}."
        if rows
        else "id_like_columns: none found.",
        issues=issues,
        rows=rows,
    )


# ======================================================================================================
# high_cardinality
# ======================================================================================================


class HighCardRow(Row):
    column: str
    n_unique: int
    unique_ratio: float


class HighCardInput(ToolInput):
    max_unique: int = Field(50, ge=2)


class HighCardOutput(IssueOutput):
    rows: list[HighCardRow] = Field(default_factory=list)


@tool()
def high_cardinality(ctx: ToolContext, inp: HighCardInput) -> HighCardOutput:
    """Categorical columns with more than ``max_unique`` levels.

    One-hot encoding blows up on these; use in-fold target or frequency encoding instead.
    """
    rows: list[HighCardRow] = []
    issues: list[Issue] = []
    n = ctx.df.height
    for meta in ctx.columns:
        if meta.name == ctx.target or meta.semantic_type != "categorical" or meta.n_unique <= inp.max_unique:
            continue
        ratio = meta.n_unique / max(n - meta.n_missing, 1)
        rows.append(HighCardRow(column=meta.name, n_unique=meta.n_unique, unique_ratio=round(ratio, 5)))
        sev: Severity = "medium" if (meta.n_unique > 200 or ratio > 0.5) else "low"
        issues.append(
            Issue(
                kind="high_cardinality",
                columns=[meta.name],
                severity=sev,
                message=(
                    f"'{meta.name}' has {meta.n_unique} levels; "
                    "use in-fold target/frequency encoding, not one-hot."
                ),
                metrics={"n_unique": meta.n_unique, "unique_ratio": round(ratio, 5)},
            )
        )
    return HighCardOutput(
        summary=f"high_cardinality: {', '.join(f'{r.column} ({r.n_unique})' for r in rows)}."
        if rows
        else f"high_cardinality: no categorical column above {inp.max_unique} levels.",
        issues=issues,
        rows=rows,
    )


# ======================================================================================================
# outliers
# ======================================================================================================


class OutlierRow(Row):
    column: str
    n_iqr: int | None
    pct_iqr: float | None
    lower_fence: float | None
    upper_fence: float | None
    n_robust_z: int | None
    pct_robust_z: float | None


class OutliersInput(ToolInput):
    iqr_k: float = Field(1.5, gt=0)
    robust_z: float = Field(3.5, gt=0)
    min_pct: float = Field(
        0.005, ge=0, description="Report a column when its robust-z outlier share is at least this."
    )


class OutliersOutput(IssueOutput):
    rows: list[OutlierRow] = Field(default_factory=list)


@tool()
def outliers(ctx: ToolContext, inp: OutliersInput) -> OutliersOutput:
    """Outlier shares per numeric column.

    Reports the share outside the IQR fences and the share with a large robust (MAD-based) z-score.
    """
    rows: list[OutlierRow] = []
    issues: list[Issue] = []
    for name in ctx.columns_of("numeric"):
        x = ctx.df[name].drop_nulls().cast(pl.Float64).to_numpy()
        if x.size < 20 or ctx.df[name].dtype == pl.Boolean:
            continue
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - inp.iqr_k * iqr, q3 + inp.iqr_k * iqr
        n_iqr = int(((x < lo) | (x > hi)).sum()) if iqr > 0 else None
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        n_z = int((np.abs(0.6745 * (x - med) / mad) > inp.robust_z).sum()) if mad > 0 else None
        pct_iqr = None if n_iqr is None else n_iqr / x.size
        pct_z = None if n_z is None else n_z / x.size
        rows.append(
            OutlierRow(
                column=name,
                n_iqr=n_iqr,
                pct_iqr=None if pct_iqr is None else round(pct_iqr, 5),
                lower_fence=finite(lo) if iqr > 0 else None,
                upper_fence=finite(hi) if iqr > 0 else None,
                n_robust_z=n_z,
                pct_robust_z=None if pct_z is None else round(pct_z, 5),
            )
        )
        if pct_z is not None and pct_z >= inp.min_pct:
            issues.append(
                Issue(
                    kind="outliers",
                    columns=[name],
                    severity="medium" if pct_z >= 0.05 else "low",
                    message=(
                        f"{pct_z:.1%} of '{name}' has |robust z| > {inp.robust_z} "
                        "(extreme values; check or winsorize)."
                    ),
                    metrics={
                        "pct_robust_z": round(pct_z, 5),
                        "pct_iqr": None if pct_iqr is None else round(pct_iqr, 5),
                    },
                )
            )
    return OutliersOutput(
        summary=f"outliers: {', '.join(top_columns(issues).split(', '))} have extreme values."
        if issues
        else "outliers: no numeric column with a notable share of extreme values.",
        issues=issues,
        rows=rows,
    )


# ======================================================================================================
# type_inconsistencies
# ======================================================================================================


class TypeRow(Row):
    column: str
    kind: str  # "mixed_numeric_text" | "label_variants"
    n_numeric_like: int | None = None
    n_non_numeric: int | None = None
    odd_tokens: list[str] = Field(default_factory=list)


class TypeInconsistenciesInput(ToolInput):
    max_tokens: int = Field(5, ge=1, le=10)


class TypeInconsistenciesOutput(IssueOutput):
    rows: list[TypeRow] = Field(default_factory=list)


@tool()
def type_inconsistencies(ctx: ToolContext, inp: TypeInconsistenciesInput) -> TypeInconsistenciesOutput:
    """Find string columns that mix numbers with text tokens, or labels differing only by case/spaces.

    Typical tokens: 'N/A', '?'.
    """
    rows: list[TypeRow] = []
    issues: list[Issue] = []
    # Columns the upload already repaired (numbers stored as text): the frame here is clean, but the user
    # should still hear that the file mixed numbers with text tokens (counts are for the uploaded file).
    ds = ctx.state.dataset if ctx.state is not None else None
    for c in ds.coercions if ds is not None else []:
        n_tok = ds.na_tokens_replaced.get(c.column, 0)
        if c.kind != "numeric" or c.column == ctx.target or (c.n_unparsed + n_tok) == 0:
            continue
        n_bad = c.n_unparsed + n_tok
        share = n_bad / max(c.n_converted + n_bad, 1)
        tokens = c.unparsed_examples or ["blank / N/A"]
        rows.append(
            TypeRow(
                column=c.column,
                kind="mixed_numeric_text",
                n_numeric_like=c.n_converted,
                n_non_numeric=n_bad,
                odd_tokens=tokens,
            )  # fmt: skip
        )
        issues.append(
            Issue(
                kind="mixed_type",
                columns=[c.column],
                severity="low",
                message=(
                    f"'{c.column}' held numbers stored as text mixed with {n_bad} non-numeric cell(s) "
                    f"({share:.1%}, e.g. {', '.join(tokens[:3])}); it was converted to numbers at upload and "
                    "those cells are treated as missing."
                ),
                metrics={"minority_pct": round(share, 5), "numeric_like_share": round(1 - share, 5)},
            )
        )
    for meta in ctx.columns:
        s = ctx.df[meta.name]
        if meta.name == ctx.target or s.dtype != pl.String:
            continue
        nn = s.drop_nulls()
        if nn.len() == 0:
            continue
        frac = numeric_like_fraction(s)
        if 0.05 <= frac < 1.0:  # a real mix: neither almost-all text nor almost-all numbers
            is_num = nn.str.strip_chars().cast(pl.Float64, strict=False).is_not_null()
            minority = nn.filter(~is_num) if frac >= 0.5 else nn.filter(is_num)
            odd = minority.value_counts(sort=True).head(inp.max_tokens)
            tokens = [str(t)[:20] for t in odd[odd.columns[0]].to_list()]
            n_num = int(is_num.sum())
            n_bad = nn.len() - n_num
            minority_pct = min(n_num, n_bad) / nn.len()
            rows.append(
                TypeRow(
                    column=meta.name,
                    kind="mixed_numeric_text",
                    n_numeric_like=n_num,
                    n_non_numeric=n_bad,
                    odd_tokens=tokens,
                )
            )
            issues.append(
                Issue(
                    kind="mixed_type",
                    columns=[meta.name],
                    severity="medium" if frac >= 0.5 else "low",
                    message=(
                        f"'{meta.name}' mixes numeric-looking values with non-numeric tokens "
                        f"({minority_pct:.1%} minority, e.g. {', '.join(tokens[:3])}); clean and cast it."
                    ),
                    metrics={"minority_pct": round(minority_pct, 5), "numeric_like_share": round(frac, 5)},
                )
            )
            continue
        if frac == 0.0 and meta.semantic_type in ("categorical", "boolean") and meta.n_unique <= 200:
            norm = nn.str.strip_chars().str.to_lowercase().n_unique()
            if norm < nn.n_unique():
                rows.append(TypeRow(column=meta.name, kind="label_variants"))
                issues.append(
                    Issue(
                        kind="label_variants",
                        columns=[meta.name],
                        severity="low",
                        message=(
                            f"'{meta.name}' has {nn.n_unique()} labels but only {norm} "
                            "after trimming/case-folding."
                        ),
                        metrics={"n_labels": int(nn.n_unique()), "n_normalized": int(norm)},
                    )
                )
    return TypeInconsistenciesOutput(
        summary=f"type_inconsistencies: {top_columns(issues)}."
        if issues
        else "type_inconsistencies: none found.",
        issues=issues,
        rows=rows,
    )


# ======================================================================================================
# single_feature_leakage_screen
# ======================================================================================================

# (metric, chance level, critical threshold, high threshold) by task type. "Near-perfect from ONE column" is
# the signature of a leaked or proxy column; these are deliberately far above honest single-feature skill.
_LEAK_THRESHOLDS = {
    "binary": ("roc_auc", 0.5, 0.98, 0.93),
    "multiclass": ("balanced_accuracy", None, 0.95, 0.85),
    "regression": ("r2", 0.0, 0.95, 0.85),
}


class LeakageRow(Row):
    column: str
    metric: str
    cv_score: float | None
    chance: float
    severity: Severity | None
    n_used: int


class LeakageScreenInput(ToolInput):
    target: str | None = None
    max_rows: int = Field(20_000, ge=1000)
    max_depth: int = Field(5, ge=1, le=12)
    folds: int | None = Field(None, ge=2, description="Default: limits.split.cv_folds.")


class LeakageScreenOutput(IssueOutput):
    target: str
    metric: str
    folds: int
    n_rows_used: int
    critical_threshold: float
    high_threshold: float
    rows: list[LeakageRow] = Field(default_factory=list)


@tool()
def single_feature_leakage_screen(ctx: ToolContext, inp: LeakageScreenInput) -> LeakageScreenOutput:
    """Cross-validated score of a small decision tree using ONE feature at a time (train only).

    A near-perfect score from a single column is suspect.
    """
    ctx.require_train("single_feature_leakage_screen")
    target = ctx.resolve_target(inp.target)
    if ctx.task_type is None:
        raise ValueError("Task type is unknown; give the context a task_type first.")
    metric, chance, crit, high = _LEAK_THRESHOLDS[ctx.task_type]
    idx = sample_rows(ctx.df.height, inp.max_rows, ctx.seed)
    df = ctx.df[idx.tolist()]
    sub = ToolContext.from_frame(df, target=target, task_type=ctx.task_type, seed=ctx.seed, limits=ctx.limits)
    y, classes = encode_target(sub, target)
    keep = np.ones(len(y), bool) if classes is not None else ~np.isnan(y)
    y = y[keep]
    folds = inp.folds or ctx.limits.split.cv_folds
    if classes is not None:
        min_count = int(np.bincount(y).min())
        folds = max(2, min(folds, min_count))
        cv = (
            StratifiedKFold(folds, shuffle=True, random_state=ctx.seed)
            if min_count >= 2
            else KFold(folds, shuffle=True, random_state=ctx.seed)
        )
        chance = 1.0 / len(classes) if ctx.task_type == "multiclass" else chance
    else:
        cv = KFold(folds, shuffle=True, random_state=ctx.seed)
    leaf = max(5, len(y) // 200)

    rows: list[LeakageRow] = []
    issues: list[Issue] = []
    for meta in ctx.columns:
        name = meta.name
        if name == target or meta.semantic_type == "text":
            continue
        x = encode_column(df[name], meta.semantic_type)[keep]
        finite_vals = x[~np.isnan(x)]
        has_nan = bool(np.isnan(x).any())
        if finite_vals.size == 0 or (np.unique(finite_vals).size < 2 and not has_nan):
            continue  # all missing, or constant with nothing to learn from
        est = (DecisionTreeClassifier if classes is not None else DecisionTreeRegressor)(
            max_depth=inp.max_depth, min_samples_leaf=leaf, random_state=ctx.seed
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                est, x.reshape(-1, 1), y, cv=cv, scoring=metric, n_jobs=ctx.n_jobs, error_score=np.nan
            )
        score = finite(np.nanmean(scores)) if np.isfinite(scores).any() else None
        sev: Severity | None = None
        if score is not None:
            sev = "critical" if score >= crit else "high" if score >= high else None
        rows.append(
            LeakageRow(
                column=name,
                metric=metric,
                cv_score=None if score is None else round(score, 5),
                chance=chance,
                severity=sev,
                n_used=int(len(y)),
            )
        )
        if sev:
            issues.append(
                Issue(
                    kind="single_feature_leakage",
                    columns=[name],
                    severity=sev,
                    message=(
                        f"'{name}' alone reaches CV {metric} = {score:.3f} "
                        f"(chance {chance:.2f}); a single column "
                        "this predictive is usually leaked or a proxy for the target."
                    ),
                    metrics={"cv_score": round(score, 5), "metric": metric, "chance": chance},
                )
            )
    rows.sort(key=lambda r: -(r.cv_score if r.cv_score is not None else -1e9))
    flagged = ", ".join(f"{i.columns[0]} ({i.metrics['cv_score']:.3f})" for i in issues)
    return LeakageScreenOutput(
        summary=(
            f"single_feature_leakage_screen ({metric}, {folds}-fold CV, train only): "
            f"suspect columns: {flagged}."
            if issues
            else f"single_feature_leakage_screen ({metric}): no column is near-perfect alone."
        ),
        issues=issues,
        target=target,
        metric=metric,
        folds=folds,
        n_rows_used=int(len(y)),
        critical_threshold=crit,
        high_threshold=high,
        rows=rows,
    )


# ======================================================================================================
# temporal_leakage_check
# ======================================================================================================

_POST_EVENT_TOKENS = {
    "post",
    "after",
    "closed",
    "close",
    "resolved",
    "resolution",
    "outcome",
    "result",
    "final",
    "end",
    "ended",
    "cancel",
    "cancelled",
    "canceled",
    "cancellation",
    "terminated",
    "termination",
    "churned",
    "default",
    "settled",
    "completed",
    "completion",
    "repaid",
    "collection",
    "collections",
    "discharge",
    "discharged",
}


class TemporalRow(Row):
    column: str
    reference: str | None
    pct_non_null: float
    after_reference_share: float | None
    target_missingness_gap: float | None
    name_hint: bool
    severity: Severity | None


class TemporalInput(ToolInput):
    target: str | None = None
    reference_column: str | None = Field(
        None, description="Time column rows are observed at (default: context time_column)."
    )
    after_threshold: float = Field(0.95, gt=0.5, le=1.0)
    gap_threshold: float = Field(0.5, gt=0.0, le=1.0)


class TemporalOutput(IssueOutput):
    reference_column: str | None
    rows: list[TemporalRow] = Field(default_factory=list)


@tool()
def temporal_leakage_check(ctx: ToolContext, inp: TemporalInput) -> TemporalOutput:
    """Datetime columns that are only known after the target event.

    Flags columns later than the reference time or filled mostly for one class.
    """
    ctx.require_train("temporal_leakage_check")
    target = ctx.resolve_target(inp.target)
    ref = inp.reference_column or ctx.time_column
    if ref is not None and ref not in ctx.df.columns:
        raise ValueError(f"Reference column {ref!r} is not in the data.")
    y, classes = encode_target(ctx, target)
    ref_vals = encode_column(ctx.df[ref], "datetime") if ref else None
    rows: list[TemporalRow] = []
    issues: list[Issue] = []
    for meta in ctx.columns:
        name = meta.name
        if meta.semantic_type != "datetime" or name in (ref, target):
            continue
        s = ctx.df[name]
        present = ~np.isnan(encode_column(s, "datetime"))
        vals = encode_column(s, "datetime")
        after = None
        if ref_vals is not None:
            both = present & ~np.isnan(ref_vals)
            after = float((vals[both] >= ref_vals[both]).mean()) if both.any() else None
        gap = None
        if present.any() and not present.all():
            if classes is not None:
                rates = [present[y == k].mean() for k in range(len(classes)) if (y == k).any()]
                gap = float(max(rates) - min(rates))
            else:
                ok = ~np.isnan(y)
                if np.std(present[ok]) > 0 and np.std(y[ok]) > 0:
                    gap = float(abs(np.corrcoef(present[ok].astype(float), y[ok])[0, 1]))
        hint = bool(set(name_tokens(name)) & _POST_EVENT_TOKENS)
        is_after = after is not None and after >= inp.after_threshold
        strong_gap = gap is not None and gap >= inp.gap_threshold
        sev: Severity | None = None
        if (is_after and strong_gap) or (strong_gap and hint):
            sev = "critical"
        elif strong_gap or (is_after and hint):
            sev = "high"
        elif hint:
            sev = "medium"
        elif is_after:
            sev = "low"
        rows.append(
            TemporalRow(
                column=name,
                reference=ref,
                pct_non_null=round(float(present.mean()), 5),
                after_reference_share=None if after is None else round(after, 5),
                target_missingness_gap=None if gap is None else round(gap, 5),
                name_hint=hint,
                severity=sev,
            )
        )
        if sev:
            bits = []
            if is_after:
                bits.append(f"is on/after '{ref}' in {after:.0%} of rows")
            if strong_gap:
                bits.append(f"is filled for very different shares of target classes (gap {gap:.2f})")
            if hint:
                bits.append("its name suggests a post-event field")
            issues.append(
                Issue(
                    kind="temporal_leakage",
                    columns=[name],
                    severity=sev,
                    message=f"'{name}' " + "; ".join(bits) + ". It may only be known after the outcome.",
                    confidence="measured" if (is_after or strong_gap) else "possible",
                    metrics={
                        "after_reference_share": None if after is None else round(after, 5),
                        "target_missingness_gap": None if gap is None else round(gap, 5),
                    },
                )
            )
    flagged = [f"{i.columns[0]} ({i.severity})" for i in issues]
    return TemporalOutput(
        summary=(
            f"temporal_leakage_check (reference: {ref or 'none'}): "
            f"suspect datetime columns: {', '.join(flagged)}."
            if issues
            else f"temporal_leakage_check (reference: {ref or 'none'}): no post-event datetime columns found."
        ),
        issues=issues,
        reference_column=ref,
        rows=rows,
    )


# ======================================================================================================
# target_proxy_names
# ======================================================================================================

_OUTCOME_TOKENS = {
    "outcome",
    "result",
    "label",
    "target",
    "resolved",
    "resolution",
    "refund",
    "chargeback",
    "cancelled",
    "canceled",
    "terminated",
    "settled",
    "converted",
    "status",
}


def _stem_overlap(a: str, b: str) -> bool:
    if a == b:
        return True
    n = min(len(a), len(b))
    return n >= 4 and a[:n] == b[:n]


class ProxyRow(Row):
    column: str
    reason: str
    severity: Severity


class ProxyNamesInput(ToolInput):
    target: str | None = None


class ProxyNamesOutput(IssueOutput):
    rows: list[ProxyRow] = Field(default_factory=list)


@tool()
def target_proxy_names(ctx: ToolContext, inp: ProxyNamesInput) -> ProxyNamesOutput:
    """Name heuristics for possible target proxies. Always labeled 'possible' (never above medium)."""
    target = ctx.resolve_target(inp.target)
    t_tokens = [t for t in name_tokens(target) if len(t) >= 3] or name_tokens(target)
    rows: list[ProxyRow] = []
    issues: list[Issue] = []
    for name in ctx.df.columns:
        if name == target:
            continue
        toks = name_tokens(name)
        overlap = [t for t in t_tokens for c in toks if _stem_overlap(t, c)]
        generic = sorted(set(toks) & _OUTCOME_TOKENS)
        if overlap:
            reason, sev = f"name shares the stem '{overlap[0]}' with the target '{target}'", "medium"
        elif generic:
            reason, sev = f"name contains outcome-like word '{generic[0]}'", "low"
        else:
            continue
        rows.append(ProxyRow(column=name, reason=reason, severity=sev))  # type: ignore[arg-type]
        issues.append(
            Issue(
                kind="target_proxy_name",
                columns=[name],
                severity=sev,  # type: ignore[arg-type]
                message=f"Possible proxy: '{name}' - {reason}. Verify it is known before the outcome.",
                confidence="possible",
            )
        )
    return ProxyNamesOutput(
        summary=f"target_proxy_names (possible only): {top_columns(issues)}."
        if issues
        else "target_proxy_names: no suspicious column names.",
        issues=issues,
        rows=rows,
    )
