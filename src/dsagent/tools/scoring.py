"""Make the final model usable (Phase 6): save it after the final evaluation, then score new data.

- ``save_final_model`` (a tool, run in code as the Principal right after ``final_holdout_evaluation``): writes
  ``runs/<id>/model/pipeline.skops`` (the fitted sklearn ``Pipeline``: feature pipeline + estimator, refit on
  ALL of train by the final evaluation) and ``model_card.json`` (target, features used with their types,
  excluded columns and why, metric, CV and held-out scores, decision threshold, training-data hashes, the
  upload-time cleaning plan, library versions, date).
- ``score_new_data`` (a typed function, no LLM, no run state change): replays the upload-time cleaning on a new
  CSV, validates its schema against the training columns (clear errors for missing / wrong-type columns; extra
  columns are listed and ignored), predicts every row (class, probability, decision at the card's threshold),
  explains up to ``max_explain_rows`` rows with SHAP (top reasons per row) and writes the scored CSV.

skops is used instead of pickle so loading a model never executes arbitrary code: every type in the file must
come from an allowlisted module (sklearn, numpy, scipy, lightgbm, xgboost, this package's feature pipeline) or
loading is refused. The held-out test split is never read here.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dsagent.core.context import ToolContext
from dsagent.core.loading import (
    _parse_dates_with,
    clean_new_data,
    normalize_na_tokens,
    parse_number_strings,
    read_raw,
)
from dsagent.core.outputs import ToolInput, ToolOutput, finite, load_output, tool
from dsagent.core.refs import RefError, RefResolver
from dsagent.core.state import ColumnCoercion, TaskType
from dsagent.tools.common import Row
from dsagent.tools.features import (
    FALSE_TOKENS,
    TRUE_TOKENS,
    feature_names,
    make_pipeline,
    to_model_frame,
)
from dsagent.tools.modeling import get_cv, predict_parts, prepare

logger = logging.getLogger("dsagent.tools.scoring")

MODEL_DIR = "model"
PIPELINE_FILE = "pipeline.skops"
CARD_FILE = "model_card.json"
SCORING_DIR = "scoring"
MAX_SCORE_ROWS = 100_000
MAX_EXPLAIN_ROWS = 200
# modules a saved model may contain types from; anything else makes loading refuse (skops "trusted" list)
TRUSTED_MODULE_PREFIXES = (
    "sklearn.",
    "numpy.",
    "scipy.",
    "lightgbm.",
    "xgboost.",
    "dsagent.tools.features.",
    "dsagent.tools.clustering.",
)
TRUSTED_EXACT = {"builtins.slice", "collections.OrderedDict", "collections.defaultdict"}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CardFeature(_M):
    name: str
    semantic_type: str  # numeric | categorical | boolean | datetime
    dtype: str  # polars dtype at training time


class CardExclusion(_M):
    column: str
    by: str  # policy | principal | user | pipeline
    reason: str


class ModelCard(_M):
    """Everything needed to understand and safely reuse the saved model. Numbers are copied from tool outputs."""

    run_id: str
    created_at: str
    target: str
    task_type: TaskType
    classes: list[str] | None = None  # class names in model output order
    positive_class: str | None = None  # binary: the class the probability and the threshold are about
    family: str
    params: dict[str, Any]
    feature_spec: dict[str, Any]
    features: list[CardFeature]  # raw input columns the pipeline reads, in order
    output_features: list[str]  # names after the feature pipeline (what SHAP explains)
    excluded: list[CardExclusion]
    coercions: list[ColumnCoercion]  # the upload-time cleaning, replayed on new data
    metric: str
    higher_is_better: bool
    cv_mean: float | None
    cv_std: float | None
    test_score: float | None
    n_train: int
    n_test: int
    threshold: float | None = None  # binary: P(positive) >= threshold -> positive decision
    threshold_source: str = ""
    training_data_sha256: str  # the uploaded file
    train_split_sha256: str
    final_eval_output_id: str
    linear_background: list[float] | None = None  # linear models: mean transformed train row (exact SHAP)
    # clustering models: the segment names (largest first) and how far from its centre a typical row lies
    segment_names: list[str] = Field(default_factory=list)
    n_segments: int | None = None
    far_distance: float | None = None  # 99th percentile of the distance to the assigned centre at training
    skops_types: list[str] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ("dsagent", "scikit-learn", "lightgbm", "xgboost", "skops", "shap", "numpy", "polars"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out


def _trusted(types: list[str]) -> list[str]:
    bad = [t for t in types if not (t.startswith(TRUSTED_MODULE_PREFIXES) or t in TRUSTED_EXACT)]
    if bad:
        raise ScoringError("The saved model contains types that are not allowlisted: " + ", ".join(bad[:5]))
    return types


# ======================================================================================================
# save_final_model (tool)
# ======================================================================================================
class SaveModelInput(ToolInput):
    final_eval_output_id: str = Field(description="Output id of the run's final_holdout_evaluation.")


class SaveModelOutput(ToolOutput):
    model_path: str  # relative to the run folder
    card_path: str
    family: str
    n_features_in: int
    threshold: float | None
    threshold_source: str
    size_kb: float


def _exclusions(ctx: ToolContext, skipped: list[tuple[str, str]], dropped: list[str]) -> list[CardExclusion]:
    state = ctx.state
    assert state is not None and ctx.paths is not None
    resolver = RefResolver(ctx.paths, state)
    excluded = set(state.excluded_columns())
    out: dict[str, CardExclusion] = {}
    for d in state.decisions:
        if d.action != "exclude_column" or d.status != "approved" or d.column not in excluded:
            continue
        try:
            why = resolver.resolve(d.rationale)
        except RefError:
            why = d.rationale
        out.setdefault(d.column, CardExclusion(column=d.column, by=d.agent, reason=why[:300]))
    for col in dropped:
        out.setdefault(
            col, CardExclusion(column=col, by="feature_spec", reason="dropped by the chosen feature spec")
        )
    for col, why in skipped:
        out.setdefault(col, CardExclusion(column=col, by="pipeline", reason=why))
    return list(out.values())


def _threshold(ctx: ToolContext, cv_ref: str) -> tuple[float | None, str]:
    """The recommended threshold of the LAST threshold_analysis on the selected model, else 0.5."""
    state = ctx.state
    assert state is not None and ctx.paths is not None
    for r in reversed(state.tool_calls):
        if r.tool != "threshold_analysis" or not r.ok:
            continue
        doc = load_output(ctx.paths, r.output_id)
        out = doc.get("output") or {}
        if out.get("cv_ref") != cv_ref:
            continue
        rec = out.get("recommended") or {}
        if rec.get("threshold") is not None:
            return float(rec["threshold"]), f"{r.output_id}: {out.get('recommended_reason', '')}"
    return 0.5, "default 0.5 (no threshold analysis on the selected model)"


@tool()
def save_final_model(ctx: ToolContext, inp: SaveModelInput) -> SaveModelOutput:
    """Save the model the final evaluation refit on all of train (skops) plus ``model_card.json``.

    Needs the fitted pipeline the final evaluation left in memory (same process); it never refits and never
    reads the held-out split. The card's numbers are copied from the final-evaluation output.
    """
    import skops.io as sio

    state, paths = ctx.state, ctx.paths
    if state is None or paths is None:
        raise RuntimeError("save_final_model needs a persisted run.")
    fitted = ctx.cache.get(f"final_model:{inp.final_eval_output_id}")
    if fitted is None:
        raise RuntimeError(
            f"No fitted model from {inp.final_eval_output_id} in memory; save_final_model must run in the same "
            "process right after final_holdout_evaluation."
        )
    fe = load_output(paths, inp.final_eval_output_id)["output"]
    res = get_cv(ctx, fe["cv_ref"])
    prep = prepare(ctx, res.metric)
    _, resolved = make_pipeline(res.spec, prep.columns, prep.target, seed=prep.seed)
    meta = {c.name: c for c in state.dataset.columns}
    features = [
        CardFeature(name=c, semantic_type=meta[c].semantic_type, dtype=meta[c].dtype)
        for c in res.input_columns
    ]
    pipe = fitted.named_steps["features"]
    background = None
    if res.family == "linear":
        background = np.asarray(pipe.transform(prep.X[res.input_columns]), dtype=float).mean(axis=0).tolist()
    threshold, source = (None, "") if prep.task_type != "binary" else _threshold(ctx, res.ref)

    out_dir = paths.dir / MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = sio.dumps(fitted)
    (out_dir / PIPELINE_FILE).write_bytes(blob)
    card = ModelCard(
        run_id=state.run_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        target=prep.target,
        task_type=prep.task_type,
        classes=prep.classes,
        positive_class=prep.classes[1] if prep.task_type == "binary" and prep.classes else None,
        family=res.family,
        params=dict(res.params),
        feature_spec=res.spec.model_dump(mode="json"),
        features=features,
        output_features=feature_names(pipe),
        excluded=_exclusions(ctx, resolved.skipped, resolved.dropped),
        coercions=list(state.dataset.coercions),
        metric=fe["metric"],
        higher_is_better=fe["higher_is_better"],
        cv_mean=fe["cv_mean"],
        cv_std=fe["cv_std"],
        test_score=fe["test_score"],
        n_train=fe["n_train"],
        n_test=fe["n_test"],
        threshold=threshold,
        threshold_source=source,
        training_data_sha256=state.dataset.sha256,
        train_split_sha256=state.dataset.split.train_sha256 if state.dataset.split else "",
        final_eval_output_id=inp.final_eval_output_id,
        linear_background=background,
        skops_types=sorted(sio.get_untrusted_types(data=blob)),
        versions=_versions(),
    )
    (out_dir / CARD_FILE).write_text(card.model_dump_json(indent=1), encoding="utf-8")
    kb = round(len(blob) / 1024, 1)
    return SaveModelOutput(
        summary=f"Saved the {res.family} pipeline ({len(features)} input columns, {kb} KB) and its model card"
        + (f"; decision threshold {threshold:.2f}." if threshold is not None else "."),
        model_path=f"{MODEL_DIR}/{PIPELINE_FILE}",
        card_path=f"{MODEL_DIR}/{CARD_FILE}",
        family=res.family,
        n_features_in=len(features),
        threshold=threshold,
        threshold_source=source,
        size_kb=kb,
    )


# ======================================================================================================
# save_cluster_model (tool)
# ======================================================================================================
class SaveClusterModelInput(ToolInput):
    recommend_ref: str = Field(description="Output id of recommend_k (clusters must have been found).")


class SaveClusterModelOutput(ToolOutput):
    model_path: str
    card_path: str
    family: str
    n_segments: int
    n_features_in: int
    size_kb: float


@tool()
def save_cluster_model(ctx: ToolContext, inp: SaveClusterModelInput) -> SaveClusterModelOutput:
    """Save the preprocessing plus the chosen clustering (skops) and its model card, so new rows can be assigned
    to the nearest segment. Refit deterministically from the run's data and seed."""
    import skops.io as sio
    from sklearn.pipeline import Pipeline

    from dsagent.tools.clustering import fit_model, load_cluster_output, prepare_matrix

    state, paths = ctx.state, ctx.paths
    if state is None or paths is None:
        raise RuntimeError("save_cluster_model needs a persisted run.")
    rec = load_cluster_output(ctx, inp.recommend_ref, "recommend_k")
    if not rec["meaningful"]:
        raise ValueError("No meaningful clusters were found, so there is no model to save.")
    prep = prepare_matrix(ctx)
    model, _ = fit_model(prep.Z, rec["algorithm"], rec["k"], ctx.seed)
    far = None
    if rec["algorithm"] == "kmeans":
        far = float(np.percentile(model.transform(prep.Z).min(axis=1), 99))
    full = Pipeline([("features", prep.pipe), ("model", model)])
    meta = {c.name: c for c in ctx.columns}
    out_dir = paths.dir / MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = sio.dumps(full)
    (out_dir / PIPELINE_FILE).write_bytes(blob)
    card = ModelCard(
        run_id=state.run_id,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        target="segment",
        task_type="clustering",
        family=rec["algorithm"],
        params={"k": rec["k"]},
        feature_spec={},
        features=[
            CardFeature(name=c, semantic_type=meta[c].semantic_type, dtype=meta[c].dtype) for c in prep.inputs
        ],
        output_features=feature_names(prep.pipe),
        excluded=_exclusions(ctx, prep.skipped, []),
        coercions=list(state.dataset.coercions),
        metric="silhouette",
        higher_is_better=True,
        cv_mean=rec["silhouette"],
        cv_std=None,
        test_score=None,
        n_train=int(prep.Z.shape[0]),
        n_test=0,
        training_data_sha256=state.dataset.sha256,
        train_split_sha256=state.dataset.unsplit_sha256 or "",
        final_eval_output_id=inp.recommend_ref,
        segment_names=[f"Segment {i + 1}" for i in range(rec["k"])],
        n_segments=rec["k"],
        far_distance=far,
        skops_types=sorted(sio.get_untrusted_types(data=blob)),
        versions=_versions(),
    )
    (out_dir / CARD_FILE).write_text(card.model_dump_json(indent=1), encoding="utf-8")
    kb = round(len(blob) / 1024, 1)
    return SaveClusterModelOutput(
        summary=f"Saved the {rec['algorithm']} clustering with {rec['k']} segments ({len(prep.inputs)} input "
        f"columns, {kb} KB) and its model card.",
        model_path=f"{MODEL_DIR}/{PIPELINE_FILE}",
        card_path=f"{MODEL_DIR}/{CARD_FILE}",
        family=rec["algorithm"],
        n_segments=rec["k"],
        n_features_in=len(prep.inputs),
        size_kb=kb,
    )


def name_segments(model_dir: str | Path, names: dict[int, str]) -> None:
    """Copy the segment names of a finished run into its saved card (text only; the model is unchanged)."""
    card = load_card(model_dir)
    card.segment_names = [names.get(i + 1, f"Segment {i + 1}") for i in range(card.n_segments or 0)]
    (Path(model_dir) / CARD_FILE).write_text(card.model_dump_json(indent=1), encoding="utf-8")


# ======================================================================================================
# loading a saved model
# ======================================================================================================
class ScoringError(ValueError):
    """New data cannot be scored. ``problems`` lists every issue in plain words (for a 4xx response)."""

    def __init__(self, message: str, problems: list[str] | None = None) -> None:
        super().__init__(message)
        self.problems = problems or []


def load_card(model_dir: str | Path) -> ModelCard:
    p = Path(model_dir) / CARD_FILE
    if not p.exists():
        raise ScoringError(
            "This run has no saved model (it predates Phase 6 or its final evaluation did not run)."
        )
    return ModelCard.model_validate_json(p.read_text(encoding="utf-8"))


def load_pipeline(model_dir: str | Path):
    """Load ``pipeline.skops``, refusing any type outside the allowlist (no arbitrary code on load)."""
    import skops.io as sio

    p = Path(model_dir) / PIPELINE_FILE
    if not p.exists():
        raise ScoringError("The saved pipeline file is missing.")
    blob = p.read_bytes()
    return sio.loads(blob, trusted=_trusted(sorted(sio.get_untrusted_types(data=blob))))


# ======================================================================================================
# score_new_data
# ======================================================================================================
class ScoreInput(_M):
    model_dir: str = Field(description="runs/<id>/model")
    data_path: str = Field(description="CSV / Parquet / Excel with the training columns (target optional).")
    max_explain_rows: int = Field(MAX_EXPLAIN_ROWS, ge=0, le=MAX_EXPLAIN_ROWS)
    top_k_reasons: int = Field(3, ge=1, le=8)
    out_path: str | None = Field(None, description="Where to write the scored CSV (default: none).")


class Reason(Row):
    feature: str  # model feature(s) after encoding, e.g. "workclass_Private" (several, comma-separated, when summed)
    column: str | None  # the input column they come from
    value: str | None  # that column's value in this row, as text
    shap: float  # summed contribution of the column (log-odds for classifiers / target units for regression)


class ScoredRow(Row):
    row: int  # 0-based position in the uploaded file
    prediction: str | float  # class name, or the predicted value
    probability: float | None = None  # binary: P(positive class); multiclass: P(predicted class)
    decision: str | None = None  # binary: the class decided at the card's threshold
    segment: int | None = None  # clustering: the assigned segment number (prediction holds its name)
    distance: float | None = None  # clustering (k-means): distance to the segment's centre
    reasons: list[Reason] = Field(default_factory=list)  # only for the first max_explain_rows rows


class SchemaReport(Row):
    ok: bool
    expected: list[str]
    missing: list[str] = Field(default_factory=list)
    extra_ignored: list[str] = Field(default_factory=list)
    wrong_type: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # repaired values, unreadable cells -> missing, etc.


class ScoreOutput(_M):
    summary: str
    n_rows: int
    n_explained: int
    task_type: TaskType
    target: str
    positive_class: str | None
    threshold: float | None
    explained_class: str | None  # what positive SHAP values push toward
    schema_report: SchemaReport
    rows: list[ScoredRow]  # every row (reasons only on the first n_explained)
    columns: list[str]  # CSV columns written
    out_path: str | None


def _check_schema(df: pl.DataFrame, card: ModelCard) -> tuple[pl.DataFrame, SchemaReport]:
    """Clean with the recorded plan, then check every expected column's presence and type."""
    expected = [f.name for f in card.features]
    known = set(expected) | {e.column for e in card.excluded} | {card.target}
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in known]
    notes: list[str] = []
    wrong: list[str] = []
    before, _ = normalize_na_tokens(df)  # what the user actually filled in (blanks / "N/A" already missing)
    df = clean_new_data(df, card.coercions)
    coerced_dates = {c.column: c for c in card.coercions if c.kind == "datetime"}
    kind_word = {"numeric": "numbers", "boolean": "yes/no values", "datetime": "dates"}
    fixes = []
    for f in card.features:
        if f.name not in df.columns:
            continue
        raw, s = before[f.name], df[f.name]
        filled = raw.is_not_null()
        n_filled = int(filled.sum())
        if n_filled == 0:
            continue
        # bring each column to the type the model was trained on (same rules as at upload)
        if f.semantic_type == "numeric" and not s.dtype.is_numeric():
            s = parse_number_strings(s.cast(pl.String))
        elif f.semantic_type == "datetime" and not isinstance(s.dtype, (pl.Datetime, pl.Date)):
            fmts = coerced_dates[f.name].formats if f.name in coerced_dates else ["iso"]
            s = _parse_dates_with(s.cast(pl.String), fmts)
        elif f.semantic_type == "boolean" and s.dtype in (pl.String, pl.Categorical):
            low = s.cast(pl.String).str.to_lowercase()
            s = s.set(~low.is_in(list(TRUE_TOKENS | FALSE_TOKENS)).fill_null(False), None)
        elif f.semantic_type == "categorical" and s.dtype != pl.String:
            s = s.cast(pl.String)
        fixes.append(s.alias(f.name))
        lost = filled & s.is_null()
        n_lost = int(lost.sum())
        if not n_lost or f.semantic_type not in kind_word:
            continue
        sample = ", ".join(
            repr(str(v)) for v in raw.filter(lost).unique(maintain_order=True).head(3).to_list()
        )
        if n_lost > n_filled / 2:
            wrong.append(f"'{f.name}' should hold {kind_word[f.semantic_type]} but holds e.g. {sample}")
        else:
            notes.append(
                f"{n_lost} value(s) in '{f.name}' are not {kind_word[f.semantic_type]} (e.g. {sample}) "
                "and were treated as missing"
            )
    if fixes:
        df = df.with_columns(fixes)
    for c in df.columns:
        n = int(df[c].null_count()) if c in expected else 0
        if n:
            notes.append(f"'{c}' has {n} missing value(s); the model imputes them as in training")
    rep = SchemaReport(
        ok=not missing and not wrong, expected=expected, missing=missing, extra_ignored=extra,
        wrong_type=wrong, notes=notes[:20],
    )  # fmt: skip
    return df, rep


def _source_column(feature: str, inputs: list[str]) -> str | None:
    """The input column an encoded feature comes from (exact name, or the longest ``<column>_`` prefix)."""
    if feature in inputs:
        return feature
    hits = [c for c in inputs if feature.startswith(c + "_")]
    return max(hits, key=len) if hits else None


def _text(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, float):
        return None if np.isnan(v) else f"{v:.6g}"
    return str(v)


def score_new_data(inp: ScoreInput) -> ScoreOutput:
    """Score a new file with a saved model: same cleaning as at upload, schema check, predictions for every row,
    the decision at the card's threshold (binary) and SHAP reasons for the first ``max_explain_rows`` rows.

    Raises ``ScoringError`` (with every problem listed) when a training column is missing or has the wrong
    type. Writes the scored CSV to ``out_path`` when given. Never touches a run's state or its test split.
    """
    from dsagent.tools.explain import _explain  # lazy: shap is heavy

    card = load_card(inp.model_dir)
    try:
        raw = read_raw(inp.data_path)
    except Exception as exc:  # noqa: BLE001
        raise ScoringError(f"Could not read the file: {exc}") from exc
    if raw.height == 0:
        raise ScoringError("The file has no rows.")
    if raw.height > MAX_SCORE_ROWS:
        raise ScoringError(f"The file has {raw.height} rows; the limit is {MAX_SCORE_ROWS} per request.")
    df, rep = _check_schema(raw, card)
    if not rep.ok:
        problems = [f"missing column '{c}'" for c in rep.missing] + rep.wrong_type
        raise ScoringError("The file does not match the columns the model was trained on.", problems)

    if card.task_type == "clustering":
        return _assign_segments(inp, card, raw, df, rep)
    model = load_pipeline(inp.model_dir)
    names = [f.name for f in card.features]
    types = {f.name: f.semantic_type for f in card.features}
    X = to_model_frame(df, names, types)
    feat, est = model.named_steps["features"], model.named_steps["model"]
    Xt = np.asarray(feat.transform(X), dtype=float)
    label, pv = predict_parts(est, Xt, card.task_type, card.family)

    n_explain = min(inp.max_explain_rows, df.height)
    shap_vals = None
    explained_class = None
    if n_explain and card.family != "dummy":
        bg = np.asarray([card.linear_background]) if card.linear_background is not None else None
        shap_vals, _, ci = _explain(est, Xt[:n_explain], None, card.family, bg)
        if card.classes is not None:
            ci = 1 if (ci is None and card.task_type == "binary") else ci
            explained_class = card.classes[ci] if ci is not None else None
    out_names = card.output_features
    sources = [_source_column(n, names) for n in out_names]

    rows: list[ScoredRow] = []
    for i in range(df.height):
        if card.task_type == "regression":
            row = ScoredRow(row=i, prediction=float(pv[i]))
        elif card.task_type == "binary":
            assert card.classes is not None
            p1 = float(pv[i, 1])
            thr = card.threshold if card.threshold is not None else 0.5
            row = ScoredRow(
                row=i,
                prediction=card.classes[int(label[i])],
                probability=finite(p1),
                decision=card.classes[1] if p1 >= thr else card.classes[0],
            )
        else:
            assert card.classes is not None
            row = ScoredRow(
                row=i, prediction=card.classes[int(label[i])], probability=finite(pv[i, int(label[i])])
            )
        if shap_vals is not None and i < n_explain:
            # SHAP is additive: the encoded features of one input column (one-hot levels, date parts) are summed,
            # so a reason is "Contract='Two year'" once, not once per one-hot level
            by_source: dict[str, tuple[float, list[str], str | None]] = {}
            for j, name in enumerate(out_names):
                src = sources[j]
                key = src or name
                total, feats, _ = by_source.get(key, (0.0, [], src))
                by_source[key] = (total + float(shap_vals[i, j]), [*feats, name], src)
            top = sorted(by_source.items(), key=lambda kv: -abs(kv[1][0]))[: inp.top_k_reasons]
            for _, (total, feats, src) in top:
                row.reasons.append(
                    Reason(
                        feature=feats[0] if len(feats) == 1 else ", ".join(feats[:4]),
                        column=src,
                        value=_text(df[src][i]) if src is not None else None,
                        shap=total,
                    )  # fmt: skip
                )
        rows.append(row)

    columns = list(raw.columns)
    out_path = None
    if inp.out_path:
        out_path = _write_csv(raw, rows, card, inp.top_k_reasons, Path(inp.out_path))
        columns = list(pd.read_csv(out_path, nrows=0).columns)
    pos = card.positive_class
    if card.task_type == "binary":
        n_pos = sum(1 for r in rows if r.decision == pos)
        head = f"Scored {len(rows)} rows: {n_pos} decided '{pos}' at threshold {card.threshold:.2f}"
    else:
        head = f"Scored {len(rows)} rows"
    return ScoreOutput(
        summary=head + f"; SHAP reasons for the first {n_explain}.",
        n_rows=len(rows),
        n_explained=n_explain,
        task_type=card.task_type,
        target=card.target,
        positive_class=pos,
        threshold=card.threshold,
        explained_class=explained_class,
        schema_report=rep,
        rows=rows,
        columns=columns,
        out_path=str(out_path) if out_path else None,
    )


def _assign_segments(
    inp: ScoreInput, card: ModelCard, raw: pl.DataFrame, df: pl.DataFrame, rep: SchemaReport
) -> ScoreOutput:
    """Clustering: put every new row into the nearest segment of the saved clustering."""
    model = load_pipeline(inp.model_dir)
    names = [f.name for f in card.features]
    X = to_model_frame(df, names, {f.name: f.semantic_type for f in card.features})
    Xt = np.asarray(model.named_steps["features"].transform(X), dtype=float)
    est = model.named_steps["model"]
    labels = est.predict(Xt)
    proba = est.predict_proba(Xt) if card.family == "gmm" else None
    dist = est.transform(Xt) if card.family == "kmeans" else None
    rows = []
    for i, label in enumerate(int(v) for v in labels):
        rows.append(
            ScoredRow(
                row=i,
                prediction=card.segment_names[label],
                segment=label + 1,
                probability=finite(proba[i, label]) if proba is not None else None,
                distance=finite(dist[i, label]) if dist is not None else None,
            )
        )
    n_far = sum(1 for r in rows if card.far_distance and r.distance and r.distance > card.far_distance)
    if n_far:
        rep.notes.append(
            f"{n_far} row(s) lie farther from every segment than almost all training rows; their segment is a "
            "weak fit."
        )
    columns = list(raw.columns)
    out_path = None
    if inp.out_path:
        out = raw.to_pandas()
        extra: dict[str, list[Any]] = {
            "segment": [r.prediction for r in rows],
            "segment_number": [r.segment for r in rows],
        }
        if proba is not None:
            extra["membership_probability"] = [r.probability for r in rows]
        if dist is not None:
            extra["distance_to_centre"] = [r.distance for r in rows]
        for name, vals in extra.items():
            out[name if name not in out.columns else f"{name}_scored"] = vals
        path = Path(inp.out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
        out_path, columns = path, list(out.columns)
    counts = np.bincount(labels, minlength=card.n_segments or 0)
    text = ", ".join(f"{int(c)} to {card.segment_names[i]}" for i, c in enumerate(counts) if c)
    return ScoreOutput(
        summary=f"Assigned {len(rows)} rows to segments: {text}.",
        n_rows=len(rows),
        n_explained=0,
        task_type="clustering",
        target=card.target,
        positive_class=None,
        threshold=None,
        explained_class=None,
        schema_report=rep,
        rows=rows,
        columns=columns,
        out_path=str(out_path) if out_path else None,
    )


def _reason_text(r: Reason) -> str:
    what = f"{r.column}={r.value}" if r.column and r.value is not None else r.feature
    return f"{what} ({r.shap:+.3f})"


def _write_csv(raw: pl.DataFrame, rows: list[ScoredRow], card: ModelCard, k: int, path: Path) -> Path:
    extra: dict[str, list[Any]] = {"prediction": [r.prediction for r in rows]}
    if card.task_type != "regression":
        extra["probability" if card.task_type == "multiclass" else f"p_{card.positive_class}"] = [
            r.probability for r in rows
        ]
    if card.task_type == "binary":
        extra["decision"] = [r.decision for r in rows]
    for j in range(k):
        extra[f"reason_{j + 1}"] = [_reason_text(r.reasons[j]) if len(r.reasons) > j else "" for r in rows]
    out = raw.to_pandas()
    for name, vals in extra.items():
        col = name if name not in out.columns else f"{name}_scored"
        out[col] = vals
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def card_summary(card: ModelCard) -> dict[str, Any]:
    """The card as plain JSON for an API/UI (no recomputation)."""
    return json.loads(card.model_dump_json(exclude={"linear_background", "skops_types"}))


__all__ = [
    "ModelCard",
    "ScoreInput",
    "ScoreOutput",
    "ScoringError",
    "card_summary",
    "load_card",
    "load_pipeline",
    "name_segments",
    "save_cluster_model",
    "save_final_model",
    "score_new_data",
]
