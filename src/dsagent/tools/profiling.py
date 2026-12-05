"""Profiling tools: describe the data and its relationship to the target. Deterministic, no LLM.

Each tool returns a Pydantic output with a short ``summary`` string (what agents read) plus full
detail (what the
UI renders). ``association_with_target`` needs the train split; the others also work pre-split.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from pydantic import Field
from scipy import stats as sps
from scipy.stats.contingency import association
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from dsagent.core.context import ToolContext
from dsagent.core.loading import infer_task_type, name_tokens
from dsagent.core.metrics import DEFAULT_METRIC
from dsagent.core.metrics import list_metrics_for_task as list_metrics_for_task_core
from dsagent.core.outputs import ToolInput, ToolOutput, finite, tool
from dsagent.core.state import SemanticType, TaskType
from dsagent.tools.common import (
    Issue,
    IssueOutput,
    Row,
    encode_column,
    encode_target,
    sample_rows,
)

# ======================================================================================================
# profile_dataset
# ======================================================================================================


class NumericStats(Row):
    min: float | None
    p01: float | None
    p25: float | None
    median: float | None
    p75: float | None
    p99: float | None
    max: float | None
    mean: float | None
    std: float | None
    skew: float | None


class ValueCount(Row):
    value: str
    count: int
    share: float


class ColumnProfile(Row):
    name: str
    dtype: str
    semantic_type: SemanticType
    n_missing: int
    pct_missing: float
    n_unique: int
    numeric: NumericStats | None = None
    top_values: list[ValueCount] | None = None
    min_value: str | None = None  # datetime columns
    max_value: str | None = None


class ProfileDatasetInput(ToolInput):
    columns: list[str] | None = Field(None, description="Restrict to these columns (default: all).")
    top_k: int = Field(5, ge=1, le=20, description="Top-k frequent values per categorical column.")


class ProfileDatasetOutput(ToolOutput):
    n_rows: int
    n_cols: int
    type_counts: dict[str, int]
    pct_missing_cells: float
    columns_with_missing: list[str]
    columns: list[ColumnProfile]


def numeric_stats(s: pl.Series) -> NumericStats | None:
    nn = s.drop_nulls().cast(pl.Float64)
    if nn.len() == 0:
        return None
    q = lambda p: finite(nn.quantile(p, interpolation="linear"))  # noqa: E731
    return NumericStats(
        min=finite(nn.min()),
        p01=q(0.01),
        p25=q(0.25),
        median=q(0.5),
        p75=q(0.75),
        p99=q(0.99),
        max=finite(nn.max()),
        mean=finite(nn.mean()),
        std=finite(nn.std()) if nn.len() > 1 else None,
        skew=finite(nn.skew()) if nn.len() > 2 else None,
    )


def top_values(s: pl.Series, k: int) -> list[ValueCount]:
    nn = s.drop_nulls()
    if nn.len() == 0:
        return []
    vc = nn.cast(pl.String).value_counts(sort=True).head(k)
    value_col, count_col = vc.columns[0], vc.columns[1]
    return [
        ValueCount(value=str(v)[:30], count=int(c), share=round(int(c) / nn.len(), 4))
        for v, c in zip(vc[value_col].to_list(), vc[count_col].to_list(), strict=True)
    ]


@tool()
def profile_dataset(ctx: ToolContext, inp: ProfileDatasetInput) -> ProfileDatasetOutput:
    """Per-column profile: type, missingness, cardinality, quantiles and top-k frequent values."""
    df = ctx.df
    names = inp.columns or df.columns
    unknown = [c for c in names if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}")
    sem = {c.name: c for c in ctx.columns}
    profiles: list[ColumnProfile] = []
    for name in names:
        s, meta = df[name], sem[name]
        p = ColumnProfile(
            name=name,
            dtype=meta.dtype,
            semantic_type=meta.semantic_type,
            n_missing=meta.n_missing,
            pct_missing=round(meta.n_missing / max(df.height, 1), 4),
            n_unique=meta.n_unique,
        )
        if s.dtype.is_numeric() and s.dtype != pl.Boolean:
            p.numeric = numeric_stats(s)
        if meta.semantic_type in ("categorical", "boolean", "unknown") or (
            meta.semantic_type == "numeric" and meta.n_unique <= 10
        ):
            p.top_values = top_values(s, inp.top_k)
        if meta.semantic_type == "datetime":
            nn = s.drop_nulls()
            if nn.len():
                p.min_value, p.max_value = str(nn.min()), str(nn.max())
        profiles.append(p)

    type_counts: dict[str, int] = {}
    for p in profiles:
        type_counts[p.semantic_type] = type_counts.get(p.semantic_type, 0) + 1
    cells = max(df.height * len(names), 1)
    miss_cells = sum(p.n_missing for p in profiles)
    with_missing = [p.name for p in sorted(profiles, key=lambda x: -x.n_missing) if p.n_missing > 0]
    heavy = [f"{p.name} ({p.pct_missing:.0%})" for p in profiles if p.pct_missing > 0.05]
    types = ", ".join(f"{v} {k}" for k, v in sorted(type_counts.items(), key=lambda kv: -kv[1]))
    summary = (
        f"{df.height} rows x {len(names)} cols ({types}). Missing cells: {miss_cells / cells:.1%}"
        + (f"; >5% missing: {', '.join(heavy[:6])}" if heavy else "; no column above 5% missing")
        + "."
    )
    return ProfileDatasetOutput(
        summary=summary,
        n_rows=df.height,
        n_cols=len(names),
        type_counts=type_counts,
        pct_missing_cells=round(miss_cells / cells, 6),
        columns_with_missing=with_missing,
        columns=profiles,
    )


# ======================================================================================================
# detect_task_type
# ======================================================================================================


class DetectTaskTypeInput(ToolInput):
    target: str | None = Field(None, description="Target column (default: the context's target).")


class DetectTaskTypeOutput(ToolOutput):
    target: str
    task_type: TaskType | None
    confidence: str
    reasons: list[str]
    n_unique: int
    alternatives: list[TaskType] = Field(default_factory=list)


@tool()
def detect_task_type(ctx: ToolContext, inp: DetectTaskTypeInput) -> DetectTaskTypeOutput:
    """Infer binary / multiclass / regression for a target column from its dtype and cardinality."""
    target = ctx.resolve_target(inp.target)
    s = ctx.df[target]
    task, conf, reasons = infer_task_type(s)
    k = int(s.drop_nulls().n_unique())
    alts: list[TaskType] = []
    if task == "multiclass" and s.dtype.is_numeric():
        alts.append("regression")
    if task == "regression" and s.dtype.is_integer() and k <= 50:
        alts.append("multiclass")
    summary = (
        f"Target '{target}': {task or 'not usable as a target'} (confidence {conf}); {'; '.join(reasons)}."
        + (f" Alternative reading: {', '.join(alts)}." if alts else "")
    )
    return DetectTaskTypeOutput(
        summary=summary,
        target=target,
        task_type=task,
        confidence=conf,
        reasons=reasons,
        n_unique=k,
        alternatives=alts,
    )


# ======================================================================================================
# suggest_targets
# ======================================================================================================

_TARGET_NAME_HINTS = {
    "target",
    "label",
    "class",
    "y",
    "outcome",
    "churn",
    "churned",
    "default",
    "defaulted",
    "fraud",
    "price",
    "sales",
    "revenue",
    "survived",
    "response",
    "converted",
    "readmitted",
    "diagnosis",
    "species",
}


class TargetCandidate(Row):
    column: str
    score: float
    task_type: TaskType | None
    reasons: list[str]


class SuggestTargetsInput(ToolInput):
    goal_text: str | None = Field(None, description="The user's goal; column names it mentions score higher.")
    top_n: int = Field(5, ge=1, le=20)


class SuggestTargetsOutput(ToolOutput):
    candidates: list[TargetCandidate]


@tool()
def suggest_targets(ctx: ToolContext, inp: SuggestTargetsInput) -> SuggestTargetsOutput:
    """Rank columns by plausibility as the prediction target (name, goal text, type, missingness)."""
    df = ctx.df
    goal_tokens = set(name_tokens(inp.goal_text or ""))
    ncols = len(ctx.columns)
    cands: list[TargetCandidate] = []
    for pos, meta in enumerate(ctx.columns):
        if meta.semantic_type in ("id_like", "text", "datetime"):
            continue
        pct_missing = meta.n_missing / max(df.height, 1)
        if pct_missing > 0.5 or meta.n_unique < 2:
            continue
        task, conf, _ = infer_task_type(df[meta.name])
        if task is None:
            continue
        score, reasons = 0.0, []
        toks = set(name_tokens(meta.name))
        if toks & _TARGET_NAME_HINTS:
            score += 3.0
            reasons.append("name looks like a target")
        if toks and toks <= (goal_tokens | {"is", "has"}):
            score += 4.0
            reasons.append("named in the goal text")
        if pos == ncols - 1:
            score += 1.0
            reasons.append("last column")
        if task == "binary":
            score += 1.5
            reasons.append("two outcomes")
        elif task == "multiclass":
            score += 1.0
            reasons.append(f"{meta.n_unique} classes")
        else:
            score += 0.5
        if pct_missing > 0:
            score -= 3.0 * pct_missing
            reasons.append(f"{pct_missing:.0%} missing")
        cands.append(
            TargetCandidate(column=meta.name, score=round(score, 3), task_type=task, reasons=reasons)
        )
    cands.sort(key=lambda c: (-c.score, c.column))
    cands = cands[: inp.top_n]
    shown = ", ".join(f"{c.column} ({c.task_type}, score {c.score:g})" for c in cands[:3]) or "none found"
    return SuggestTargetsOutput(summary=f"Most plausible targets: {shown}.", candidates=cands)


# ======================================================================================================
# list_metrics_for_task
# ======================================================================================================


class ListMetricsInput(ToolInput):
    # prediction tasks only: a clustering run has no metric to choose
    task_type: Literal["binary", "multiclass", "regression"] = Field(
        description="binary, multiclass or regression."
    )


class MetricOption(Row):
    name: str
    higher_is_better: bool
    description: str


class ListMetricsOutput(ToolOutput):
    task_type: TaskType
    metrics: list[MetricOption]
    default_metric: str


@tool()
def list_metrics_for_task(ctx: ToolContext, inp: ListMetricsInput) -> ListMetricsOutput:
    """Metrics valid for a task type (with direction) and the default one. Pick the primary metric from
    these."""
    infos = list_metrics_for_task_core(inp.task_type)
    default = DEFAULT_METRIC[inp.task_type]
    return ListMetricsOutput(
        summary=f"Valid {inp.task_type} metrics: "
        + ", ".join(f"{m.name} ({'higher' if m.higher_is_better else 'lower'} is better)" for m in infos)
        + f". Default: {default}.",
        task_type=inp.task_type,
        metrics=[
            MetricOption(name=m.name, higher_is_better=m.higher_is_better, description=m.description)
            for m in infos
        ],
        default_metric=default,
    )


# ======================================================================================================
# target_distribution
# ======================================================================================================


class ClassCount(Row):
    label: str
    count: int
    share: float


class TargetDistributionInput(ToolInput):
    target: str | None = None


class TargetDistributionOutput(IssueOutput):
    target: str
    task_type: TaskType | None
    n_non_null: int
    n_missing: int
    classes: list[ClassCount] = Field(default_factory=list)
    minority_share: float | None = None
    imbalance_ratio: float | None = None
    numeric: NumericStats | None = None
    n_zero: int | None = None


@tool()
def target_distribution(ctx: ToolContext, inp: TargetDistributionInput) -> TargetDistributionOutput:
    """Class balance for classification, or distribution shape for regression. Flags imbalance."""
    target = ctx.resolve_target(inp.target)
    s = ctx.df[target]
    nn = s.drop_nulls()
    n, n_missing = nn.len(), int(s.null_count())
    task = ctx.task_type
    issues: list[Issue] = []
    out = dict(target=target, task_type=task, n_non_null=n, n_missing=n_missing)
    if n_missing:
        issues.append(
            Issue(
                kind="missing_target",
                columns=[target],
                severity="medium",
                message=f"{n_missing} rows have a missing target.",
                metrics={"n_missing": n_missing},
            )
        )

    if task in ("binary", "multiclass"):
        vc = nn.cast(pl.String).value_counts(sort=True)
        labels, counts = vc[vc.columns[0]].to_list(), vc[vc.columns[1]].to_list()
        classes = [
            ClassCount(label=str(lab), count=int(c), share=round(c / n, 5))
            for lab, c in zip(labels, counts, strict=True)
        ]
        minority, majority = min(counts), max(counts)
        ratio = majority / minority
        share = minority / n
        sev = "high" if ratio >= 20 else "medium" if ratio >= 9 else "low" if ratio >= 4 else None
        if sev:
            smallest = classes[-1].label
            issues.append(
                Issue(
                    kind="class_imbalance",
                    columns=[target],
                    severity=sev,
                    message=(
                        f"Smallest class '{smallest}' is {share:.1%} of rows "
                        f"(majority:minority = {ratio:.1f}:1)."
                    ),
                    metrics={"minority_share": round(share, 5), "imbalance_ratio": round(ratio, 2)},
                )
            )
        if minority < 20:
            issues.append(
                Issue(
                    kind="rare_class",
                    columns=[target],
                    severity="medium",
                    message=f"Smallest class has only {minority} rows; CV folds may lack it.",
                    metrics={"minority_count": int(minority)},
                )
            )
        parts = ", ".join(f"{c.label}={c.share:.1%}" for c in classes[:5])
        summary = f"{task} target '{target}': {len(classes)} classes ({parts}); imbalance {ratio:.1f}:1." + (
            " HEAVY imbalance: use PR-AUC / stratified CV." if sev in ("high", "medium") else ""
        )
        return TargetDistributionOutput(
            summary=summary,
            classes=classes,
            minority_share=round(share, 5),
            imbalance_ratio=round(ratio, 3),
            issues=issues,
            **out,
        )

    stats = numeric_stats(s) if s.dtype.is_numeric() else None
    n_zero = int((nn == 0).sum()) if s.dtype.is_numeric() else None
    if stats and stats.skew is not None and abs(stats.skew) > 1.0:
        issues.append(
            Issue(
                kind="skewed_target",
                columns=[target],
                severity="low",
                message=f"Target skewness is {stats.skew:.2f}; consider a transform or robust loss.",
                metrics={"skew": round(stats.skew, 3)},
            )
        )
    summary = (
        f"regression target '{target}': mean {stats.mean:.4g}, std {stats.std:.4g}, "
        f"median {stats.median:.4g}, "
        f"range [{stats.min:.4g}, {stats.max:.4g}], skew {stats.skew:.2f}."
        if stats and stats.std is not None and stats.skew is not None
        else f"target '{target}' distribution."
    )
    return TargetDistributionOutput(summary=summary, numeric=stats, n_zero=n_zero, issues=issues, **out)


# ======================================================================================================
# association_with_target
# ======================================================================================================


class AssociationRow(Row):
    column: str
    semantic_type: SemanticType
    mutual_info: float  # nats, >= 0
    association: float  # 0..1: |Pearson| (num-num), correlation ratio eta (num-cat), Cramer's V (cat-cat)
    association_kind: str
    signed_correlation: float | None = None  # Pearson, only for numeric feature vs numeric/binary target
    spearman: float | None = None


class AssociationInput(ToolInput):
    target: str | None = None
    max_rows: int = Field(20_000, ge=1000, description="Seeded row subsample for MI.")
    max_categories: int = Field(50, ge=5, description="Rarer categories are lumped into one level.")


class AssociationOutput(ToolOutput):
    target: str
    task_type: TaskType
    n_rows_used: int
    rows: list[AssociationRow]
    skipped: dict[str, str] = Field(default_factory=dict)


def _lump(codes: np.ndarray, max_categories: int) -> np.ndarray:
    """Keep the ``max_categories`` most frequent codes; map the rest (and NaN) to one extra level."""
    out = np.full(codes.shape, -1, dtype=int)
    ok = ~np.isnan(codes)
    vals, counts = np.unique(codes[ok], return_counts=True)
    keep = vals[np.argsort(-counts, kind="stable")[:max_categories]]
    for new, v in enumerate(keep):
        out[codes == v] = new
    return out


def _eta(values: np.ndarray, groups: np.ndarray) -> float:
    """Correlation ratio of numeric ``values`` by categorical ``groups`` (0..1)."""
    ok = ~np.isnan(values)
    v, g = values[ok], groups[ok]
    if v.size < 3:
        return 0.0
    total = ((v - v.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    between = 0.0
    for lvl in np.unique(g):
        sub = v[g == lvl]
        between += sub.size * (sub.mean() - v.mean()) ** 2
    return float(np.sqrt(min(1.0, between / total)))


def _cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    ia, ib = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    table = np.zeros((ia.max() + 1, ib.max() + 1), dtype=np.int64)
    np.add.at(table, (ia, ib), 1)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    return float(association(table, method="cramer", correction=True))


@tool()
def association_with_target(ctx: ToolContext, inp: AssociationInput) -> AssociationOutput:
    """MI plus Pearson / correlation ratio / Cramer's V of each feature with the target (train only)."""
    ctx.require_train("association_with_target")
    target = ctx.resolve_target(inp.target)
    if ctx.task_type is None:
        raise ValueError("Task type is unknown; run detect_task_type first or give the context a task_type.")
    classification = ctx.task_type in ("binary", "multiclass")
    idx = sample_rows(ctx.df.height, inp.max_rows, ctx.seed)
    df = ctx.df[idx.tolist()]
    sub_ctx = ToolContext.from_frame(
        df, target=target, task_type=ctx.task_type, seed=ctx.seed, limits=ctx.limits
    )
    y, _ = encode_target(sub_ctx, target)
    y_ok = np.ones(len(y), bool) if classification else ~np.isnan(y)

    feats: list[str] = []
    skipped: dict[str, str] = {}
    for meta in ctx.columns:
        if meta.name == target:
            continue
        if meta.semantic_type == "text":
            skipped[meta.name] = "free text"
        elif meta.n_unique < 2:
            skipped[meta.name] = "constant"
        else:
            feats.append(meta.name)

    cols, discrete, rows_meta = [], [], []
    for name in feats:
        sem = ctx.semantic(name)
        x = encode_column(df[name], sem)
        is_cat = sem in ("categorical", "boolean", "unknown", "id_like") or df[name].dtype == pl.String
        cols.append(x)
        discrete.append(bool(is_cat))
        rows_meta.append((name, sem, is_cat, x))

    rows: list[AssociationRow] = []
    if feats:
        X = np.column_stack(cols)
        for j in range(X.shape[1]):  # impute for MI only
            col = X[:, j]
            nanm = np.isnan(col)
            if nanm.any():
                X[nanm, j] = -1.0 if discrete[j] else (np.nanmedian(col) if (~nanm).any() else 0.0)
        mi_fn = mutual_info_classif if classification else mutual_info_regression
        mi = mi_fn(
            X[y_ok], y[y_ok], discrete_features=np.array(discrete), random_state=ctx.seed, n_jobs=ctx.n_jobs
        )

        for (name, sem, is_cat, x), mi_j in zip(rows_meta, mi, strict=True):
            signed = spear = None
            xs, ys = x[y_ok], y[y_ok]
            if classification:
                if is_cat:
                    kind, val = "cramers_v", _cramers_v(_lump(xs, inp.max_categories), ys)
                else:
                    kind, val = "eta", _eta(xs, ys)
                    if ctx.task_type == "binary":
                        m = ~np.isnan(xs)
                        if m.sum() > 2 and np.std(xs[m]) > 0 and np.std(ys[m]) > 0:
                            signed = finite(np.corrcoef(xs[m], ys[m])[0, 1])
            else:
                if is_cat:
                    kind, val = "eta", _eta(ys, _lump(xs, inp.max_categories))
                else:
                    m = ~np.isnan(xs)
                    if m.sum() > 2 and np.std(xs[m]) > 0 and np.std(ys[m]) > 0:
                        signed = finite(np.corrcoef(xs[m], ys[m])[0, 1])
                        spear = finite(sps.spearmanr(xs[m], ys[m]).statistic)
                    kind, val = "abs_pearson", abs(signed) if signed is not None else 0.0
            rows.append(
                AssociationRow(
                    column=name,
                    semantic_type=sem,
                    mutual_info=round(max(float(mi_j), 0.0), 6),
                    association=round(float(val), 6),
                    association_kind=kind,
                    signed_correlation=None if signed is None else round(signed, 6),
                    spearman=None if spear is None else round(spear, 6),
                )
            )
        rows.sort(key=lambda r: (-r.mutual_info, r.column))

    top = ", ".join(
        f"{r.column} (MI {r.mutual_info:.3f}, {r.association_kind} {r.association:.2f})" for r in rows[:5]
    )
    summary = f"Strongest associations with '{target}' on train ({len(df)} rows): {top or 'none'}."
    return AssociationOutput(
        summary=summary,
        target=target,
        task_type=ctx.task_type,
        n_rows_used=len(df),
        rows=rows,
        skipped=skipped,
    )
