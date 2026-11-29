"""Modeling tools: baselines, model-family comparison by cross-validation, leaderboard, and the guarded final
holdout evaluation.

Rules this module enforces:
- All development runs on the TRAIN split. Every model sees the *same* seeded folds (stratified for
  classification, time-ordered expanding windows when the data has a time column), so scores are comparable.
- Fitted feature steps are refit inside every fold (see ``tools.features``), so nothing leaks across folds.
- CPU only, ``n_jobs`` from ``config/limits.yaml`` (default 2). Users cannot override device or thread
settings.
- Only ``final_holdout_evaluation`` reads the held-out test split, once, inside
``step_scope(final_evaluation)``.

The CV engine (``prepare`` / ``cross_validate`` / ``fit_fold``) is plain Python so that the tuning and explain
tools reuse it. Out-of-fold predictions stay in memory (``ctx.cache``) for the chart tools; they are never
written into tool outputs.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl
from pydantic import Field
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from dsagent.core.context import ToolContext
from dsagent.core.metrics import DEFAULT_METRIC, METRICS, compute_metric, get_metric, list_metrics_for_task
from dsagent.core.outputs import ToolInput, ToolOutput, finite, tool
from dsagent.core.splitting import HeldOutAccessError, load_test_for_final_eval, step_scope
from dsagent.core.state import ColumnMeta, StepKind, TaskType
from dsagent.tools.common import Row, encode_target
from dsagent.tools.features import FeatureSpec, Resolved, make_pipeline, to_model_frame

logger = logging.getLogger("dsagent.tools.modeling")

Family = Literal["linear", "random_forest", "lightgbm", "xgboost"]
ParamValue = float | int | str | bool | None
_FORBIDDEN_PARAMS = {
    "n_jobs",
    "thread_count",
    "num_threads",
    "nthread",
    "device",
    "device_type",
    "gpu_id",
    "gpu_use_dp",
    "random_state",
    "seed",
    "verbose",
    "verbosity",
}
RARE_POSITIVE_SHARE = 0.10  # below this a binary target counts as imbalanced -> pr_auc


# ---- folds --------------------------------------------------------------------------------------------
@dataclass
class CVPlan:
    scheme: Literal["stratified_kfold", "kfold", "time_series"]
    splits: list[tuple[np.ndarray, np.ndarray]]
    fingerprint: str
    time_rank: np.ndarray | None = None  # position of each row in time order (time_series scheme only)

    @property
    def n_folds(self) -> int:
        return len(self.splits)


def make_cv_plan(
    y: np.ndarray, task_type: TaskType, folds: int, seed: int, time_order: np.ndarray | None = None
) -> CVPlan:
    """Seeded folds. Identical inputs give identical folds, so every model is scored on the same ones."""
    n = len(y)
    rank = None
    if time_order is not None:
        rank = np.empty(n, dtype=np.int64)
        rank[time_order] = np.arange(n)
    if time_order is not None:
        if n < folds + 1:
            raise ValueError(f"Need at least {folds + 1} rows for {folds} time-ordered folds, got {n}.")
        splits = [
            (np.sort(time_order[tr]), np.sort(time_order[te]))
            for tr, te in TimeSeriesSplit(n_splits=folds).split(time_order)
        ]
        scheme = "time_series"
    elif task_type in ("binary", "multiclass") and np.bincount(y).min() >= 2:
        k = min(folds, int(np.bincount(y).min()))
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(n), y))
        scheme = "stratified_kfold"
    else:
        splits = list(KFold(folds, shuffle=True, random_state=seed).split(np.zeros(n)))
        scheme = "kfold"
    h = hashlib.sha256()
    for _, te in splits:
        h.update(np.ascontiguousarray(te, dtype=np.int64).tobytes())
    return CVPlan(scheme, [(np.asarray(a), np.asarray(b)) for a, b in splits], h.hexdigest()[:12], rank)


def default_primary_metric(task_type: TaskType, y: np.ndarray) -> str:
    """Pick the primary metric. Never accuracy: rare positives -> pr_auc, else roc_auc (binary); macro_f1
    (multiclass); rmse (regression)."""
    if task_type == "binary":
        share = float(np.mean(y == 1)) if len(y) else 0.5
        return "pr_auc" if min(share, 1 - share) < RARE_POSITIVE_SHARE else DEFAULT_METRIC["binary"]
    return DEFAULT_METRIC[task_type]


@dataclass
class Prepared:
    """Everything a CV run needs, built once from a ToolContext (TRAIN rows only)."""

    columns: list[ColumnMeta]
    target: str
    task_type: TaskType
    X: pd.DataFrame
    y: np.ndarray
    classes: list[str] | None
    metric: str
    higher_is_better: bool
    plan: CVPlan
    seed: int
    n_jobs: int
    types: dict[str, str]
    feature_names_in: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.classes) if self.classes else 0

    @property
    def metric_names(self) -> list[str]:
        return [m.name for m in list_metrics_for_task(self.task_type)]


def prepare(
    ctx: ToolContext, metric: str | None = None, folds: int | None = None, seed: int | None = None
) -> Prepared:
    """Convert the TRAIN frame once (polars -> pandas at the sklearn boundary) and build the shared folds."""
    ctx.require_train("modeling")
    target = ctx.resolve_target()
    if ctx.task_type is None:
        raise ValueError("Task type is unknown; give the context a task_type first.")
    seed = ctx.seed if seed is None else seed
    folds = ctx.limits.split.cv_folds if folds is None else folds
    metric = metric or (ctx.state.goal.metric if ctx.state is not None else None)
    key = (metric, folds, seed)
    cache: dict = ctx.cache.setdefault("__prepared__", {})
    if key in cache:
        return cache[key]
    y, classes = encode_target(ctx, target)
    metric = metric or default_primary_metric(ctx.task_type, y)
    m = get_metric(metric, ctx.task_type)
    time_order = None
    if ctx.time_column and ctx.time_column in ctx.df.columns:
        time_order = ctx.df[ctx.time_column].arg_sort(nulls_last=False).to_numpy()
    plan = make_cv_plan(y, ctx.task_type, folds, seed, time_order)
    names = [c.name for c in ctx.columns if c.name != target]
    types = {c.name: c.semantic_type for c in ctx.columns}
    prep = Prepared(
        columns=list(ctx.columns),
        target=target,
        task_type=ctx.task_type,
        X=to_model_frame(ctx.df, names, types),
        y=y,
        classes=classes,
        metric=metric,
        higher_is_better=m.higher_is_better,
        plan=plan,
        seed=seed,
        n_jobs=ctx.n_jobs,
        types=types,
        feature_names_in=names,
    )
    cache[key] = prep
    return prep


# ---- estimators ---------------------------------------------------------------------------------------
def make_estimator(
    family: str, params: dict[str, Any], task_type: TaskType, seed: int, n_jobs: int
) -> BaseEstimator:
    """Estimator with CPU-only defaults. ``params`` override the model hyperparameters (not device/threads).

    Unknown names are rejected (LightGBM would otherwise silently ignore a typo)."""
    bad = sorted(set(params) & _FORBIDDEN_PARAMS)
    if bad:
        raise ValueError(f"Parameter(s) {bad} are controlled by config/limits.yaml and cannot be set.")
    if params:
        valid = set(_build_estimator(family, {}, task_type, seed, n_jobs).get_params())
        unknown = sorted(set(params) - valid)
        if unknown:
            raise ValueError(f"Invalid parameter(s) for {family}: {unknown}.")
    return _build_estimator(family, params, task_type, seed, n_jobs)


def _build_estimator(
    family: str, params: dict[str, Any], task_type: TaskType, seed: int, n_jobs: int
) -> BaseEstimator:
    clf = task_type in ("binary", "multiclass")
    try:
        if family == "dummy":
            return DummyClassifier(strategy="prior") if clf else DummyRegressor(strategy="mean")
        if family == "linear":
            kw = {"max_iter": 1000, "random_state": seed, **params}
            return (
                LogisticRegression(**kw) if clf else Ridge(**{k: v for k, v in kw.items() if k != "max_iter"})
            )
        if family == "random_forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

            kw = {"n_estimators": 100, "min_samples_leaf": 2, **params}
            cls = RandomForestClassifier if clf else RandomForestRegressor
            return cls(**kw, n_jobs=n_jobs, random_state=seed)
        if family == "lightgbm":
            from lightgbm import LGBMClassifier, LGBMRegressor

            kw = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31, **params}
            cls = LGBMClassifier if clf else LGBMRegressor
            return cls(**kw, n_jobs=n_jobs, random_state=seed, verbose=-1, force_row_wise=True)
        if family == "xgboost":
            from xgboost import XGBClassifier, XGBRegressor

            kw = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 6, **params}
            cls = XGBClassifier if clf else XGBRegressor
            return cls(**kw, n_jobs=n_jobs, random_state=seed, verbosity=0, tree_method="hist", device="cpu")
    except TypeError as exc:
        raise ValueError(f"Invalid parameter for {family}: {exc}") from exc
    raise ValueError(f"Unknown model family {family!r}.")


def predict_parts(
    model: Any, Xt: np.ndarray, task_type: TaskType, family: str, n_iter: int | None = None
) -> tuple[np.ndarray | None, np.ndarray]:
    """(label, proba_or_value). Classification: proba is (n, k); regression: label is None, 2nd is the value.
    ``n_iter`` predicts with only the first ``n_iter`` boosting rounds (lightgbm / xgboost)."""
    kw: dict[str, Any] = {}
    if n_iter is not None:
        if family == "lightgbm":
            kw["num_iteration"] = int(n_iter)
        elif family == "xgboost":
            kw["iteration_range"] = (0, int(n_iter))
    if task_type == "regression":
        return None, np.asarray(model.predict(Xt, **kw), dtype=float)
    proba = np.asarray(model.predict_proba(Xt, **kw), dtype=float)
    proba = proba / proba.sum(
        axis=1, keepdims=True
    )  # remove float drift so log_loss sees exact distributions
    return proba.argmax(axis=1), proba


def score_parts(
    task_type: TaskType,
    names: list[str],
    y: np.ndarray,
    label: np.ndarray | None,
    pv: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    """Every metric valid for the task, from one fold's predictions (NaN when not computable)."""
    out: dict[str, float] = {}
    labels = list(range(n_classes)) if n_classes else None
    for name in names:
        m = METRICS[name]
        if m.needs == "label":
            arg = label
        elif m.needs == "proba":
            arg = pv[:, 1] if task_type == "binary" and pv.ndim == 2 else pv
        else:
            arg = pv
        try:
            out[name] = compute_metric(name, y, arg, task_type, labels=labels)
        except ValueError:  # e.g. a fold with a single class cannot give an AUC
            out[name] = float("nan")
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1) of the finite values."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


# ---- the CV engine ------------------------------------------------------------------------------------
@dataclass
class CVResult:
    ref: str
    family: str
    params: dict[str, Any]
    spec: FeatureSpec
    metric: str
    higher_is_better: bool
    plan: CVPlan
    input_columns: list[str]
    fold_scores: list[float]
    train_scores: list[float]
    metrics_mean: dict[str, float]
    metrics_std: dict[str, float]
    fit_seconds: float
    n_features_out: int
    oof: np.ndarray  # (n, k) probabilities or (n,) values; NaN where a row was never held out
    covered: np.ndarray
    y: np.ndarray  # encoded target (class codes or values), row-aligned with ``oof``
    classes: list[str] | None
    task_type: TaskType
    warnings: list[str] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return mean_std(self.fold_scores)[0]

    @property
    def std(self) -> float:
        return mean_std(self.fold_scores)[1]

    @property
    def train_mean(self) -> float:
        return mean_std(self.train_scores)[0]


def build_parts(
    prep: Prepared, family: str, params: dict[str, Any], spec: FeatureSpec
) -> tuple[Pipeline, BaseEstimator, Resolved]:
    """Unfitted (feature pipeline, estimator, resolved spec). Linear models also get standardized numerics."""
    pipe, res = make_pipeline(
        spec, prep.columns, prep.target, scale_numeric=(family == "linear"), seed=prep.seed
    )
    est = make_estimator(family, params, prep.task_type, prep.seed, prep.n_jobs)
    return pipe, est, res


def fit_fold(
    prep: Prepared,
    pipe: Pipeline,
    est: BaseEstimator,
    X_in: pd.DataFrame,
    tr: np.ndarray,
    te: np.ndarray,
) -> tuple[Pipeline, Any, np.ndarray, np.ndarray]:
    """Fit a fresh copy of the feature pipeline and model on the TRAIN rows ``tr`` only, then transform both
    ``tr`` and the held-out ``te``. Returns (fitted_pipe, fitted_model, Xt_train, Xt_test)."""
    p, m = clone(pipe), clone(est)
    Xt_tr = p.fit_transform(X_in.iloc[tr], prep.y[tr])
    Xt_te = p.transform(X_in.iloc[te])
    m.fit(Xt_tr, prep.y[tr])
    return p, m, Xt_tr, Xt_te


def cross_validate(
    prep: Prepared,
    family: str,
    params: dict[str, Any],
    spec: FeatureSpec,
    *,
    ref: str = "",
    primary_only: bool = False,
) -> CVResult:
    """Cross-validate one model family on the shared folds. Every fitted step is refit inside each fold."""
    t0 = time.perf_counter()
    pipe, est, res = build_parts(prep, family, params, spec)
    X_in = prep.X[res.input_columns]
    task, k = prep.task_type, prep.n_classes
    names = [prep.metric] if primary_only else prep.metric_names
    n = len(prep.y)
    oof = np.full((n, k) if k else (n,), np.nan)
    covered = np.zeros(n, dtype=bool)
    fold_rows: list[dict[str, float]] = []
    train_scores: list[float] = []
    warns: list[str] = []
    n_out = 0
    for i, (tr, te) in enumerate(prep.plan.splits):
        if k and len(np.unique(prep.y[tr])) < k:
            warns.append(f"fold {i}: training rows miss a class; fold skipped")
            continue
        p, m, Xt_tr, Xt_te = fit_fold(prep, pipe, est, X_in, tr, te)
        n_out = Xt_tr.shape[1]
        label, pv = predict_parts(m, Xt_te, task, family)
        fold_rows.append(score_parts(task, names, prep.y[te], label, pv, k))
        tl, tp = predict_parts(m, Xt_tr, task, family)
        train_scores.append(score_parts(task, [prep.metric], prep.y[tr], tl, tp, k)[prep.metric])
        oof[te] = pv
        covered[te] = True
    if not fold_rows:
        raise ValueError("No fold could be scored (every training fold was missing a class).")
    metrics_mean, metrics_std = {}, {}
    for name in names:
        metrics_mean[name], metrics_std[name] = mean_std([r[name] for r in fold_rows])
    return CVResult(
        ref=ref,
        family=family,
        params=dict(params),
        spec=spec,
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        plan=prep.plan,
        input_columns=res.input_columns,
        fold_scores=[r[prep.metric] for r in fold_rows],
        train_scores=train_scores,
        metrics_mean=metrics_mean,
        metrics_std=metrics_std,
        fit_seconds=time.perf_counter() - t0,
        n_features_out=n_out,
        oof=oof,
        covered=covered,
        y=prep.y,
        classes=prep.classes,
        task_type=task,
        warnings=warns,
    )


def register(ctx: ToolContext, res: CVResult) -> CVResult:
    ctx.cache.setdefault("cv_registry", {})[res.ref] = res
    return res


def get_cv(ctx: ToolContext, ref: str) -> CVResult:
    """A CV result produced earlier in this session (by ``train_cv`` / ``baseline``), by its reference."""
    reg: dict[str, CVResult] = ctx.cache.get("cv_registry", {})
    if ref not in reg:
        raise KeyError(
            f"No cross-validation result {ref!r} in memory (known: {sorted(reg)}). Run train_cv again; "
            "out-of-fold predictions are not stored in the run folder."
        )
    return reg[ref]


# ---- tool outputs -------------------------------------------------------------------------------------
class ModelScores(Row):
    ref: str
    family: str
    params: dict[str, ParamValue]
    spec_id: str
    metric: str
    higher_is_better: bool
    scheme: str
    folds: int
    cv_fingerprint: str
    mean: float | None
    std: float | None
    fold_scores: list[float | None]
    train_mean: float | None  # same metric on the training folds (for the overfit gap)
    metrics_mean: dict[str, float | None]
    metrics_std: dict[str, float | None]
    fit_seconds: float
    n_features_out: int
    warnings: list[str] = Field(default_factory=list)


def _scores(res: CVResult) -> ModelScores:
    return ModelScores(
        ref=res.ref,
        family=res.family,
        params={k: v for k, v in res.params.items()},
        spec_id=res.spec.spec_id,
        metric=res.metric,
        higher_is_better=res.higher_is_better,
        scheme=res.plan.scheme,
        folds=len(res.fold_scores),
        cv_fingerprint=res.plan.fingerprint,
        mean=finite(res.mean),
        std=finite(res.std),
        fold_scores=[finite(s) for s in res.fold_scores],
        train_mean=finite(res.train_mean),
        metrics_mean={k: finite(v) for k, v in res.metrics_mean.items()},
        metrics_std={k: finite(v) for k, v in res.metrics_std.items()},
        fit_seconds=round(res.fit_seconds, 3),
        n_features_out=res.n_features_out,
        warnings=res.warnings,
    )


def _fmt(res: CVResult) -> str:
    return f"{res.mean:.4f} +/- {res.std:.4f}"


# ---- train_cv -----------------------------------------------------------------------------------------
class TrainCVInput(ToolInput):
    family: Family
    params: dict[str, ParamValue] = Field(default_factory=dict, description="Model hyperparameters only.")
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    metric: str | None = Field(None, description="Default: pr_auc/roc_auc, macro_f1 or rmse by task.")
    folds: int | None = Field(None, ge=2, le=10, description="Default: limits.split.cv_folds.")
    seed: int | None = Field(None, description="Default: the run seed.")


class TrainCVOutput(ModelScores, ToolOutput):
    pass


@tool()
def train_cv(ctx: ToolContext, inp: TrainCVInput) -> TrainCVOutput:
    """Cross-validate one model family on the TRAIN split (seeded shared folds, CPU, ``n_jobs`` from limits).

    Reports the primary metric as mean and std across folds, every other metric for the task, the same metric
    on the training folds (overfit gap), and keeps out-of-fold predictions in memory for the chart tools.
    """
    prep = prepare(ctx, inp.metric, inp.folds, inp.seed)
    res = register(
        ctx, cross_validate(prep, inp.family, inp.params, inp.spec, ref=ctx.current_output_id or "")
    )
    return TrainCVOutput(
        summary=f"{inp.family} {prep.metric} = {_fmt(res)} over {len(res.fold_scores)} {res.plan.scheme} "
        f"folds (train {res.train_mean:.4f}); {res.n_features_out} features; {res.fit_seconds:.1f}s.",
        **_scores(res).model_dump(),
    )


# ---- baseline -----------------------------------------------------------------------------------------
class BaselineInput(ToolInput):
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    metric: str | None = None
    folds: int | None = Field(None, ge=2, le=10)
    seed: int | None = None


class BaselineOutput(ToolOutput):
    metric: str
    higher_is_better: bool
    dummy: ModelScores
    linear: ModelScores
    linear_beats_dummy_by: float | None  # in metric units, positive = linear better


@tool()
def baseline(ctx: ToolContext, inp: BaselineInput) -> BaselineOutput:
    """Score a dummy model (class prior / mean) and a simple linear model on the same folds.

    Every other model must beat these; the dummy shows what "no signal" scores on this metric.
    """
    prep = prepare(ctx, inp.metric, inp.folds, inp.seed)
    oid = ctx.current_output_id or ""
    dummy = register(ctx, cross_validate(prep, "dummy", {}, inp.spec, ref=f"{oid}:dummy"))
    linear = register(ctx, cross_validate(prep, "linear", {}, inp.spec, ref=f"{oid}:linear"))
    gain = linear.mean - dummy.mean
    gain = gain if prep.higher_is_better else -gain
    return BaselineOutput(
        summary=f"{prep.metric}: dummy {_fmt(dummy)}, linear {_fmt(linear)}; "
        f"linear is {'better' if gain > 0 else 'not better'} than dummy by {abs(gain):.4f}.",
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        dummy=_scores(dummy),
        linear=_scores(linear),
        linear_beats_dummy_by=finite(gain),
    )


# ---- leaderboard --------------------------------------------------------------------------------------
def ranked_results(ctx: ToolContext, refs: list[str] | None) -> list[CVResult]:
    """CV results (default: all in memory), best first. They must share the metric and the exact same
    folds."""
    reg: dict[str, CVResult] = ctx.cache.get("cv_registry", {})
    use = refs if refs else list(reg)
    if not use:
        raise ValueError("No CV results to rank; run baseline/train_cv first.")
    results = [get_cv(ctx, r) for r in use]
    if len({(r.metric, r.plan.fingerprint) for r in results}) > 1:
        raise ValueError("Results use different metrics or different folds; they are not comparable.")
    hib = results[0].higher_is_better
    return sorted(results, key=lambda r: -r.mean if hib else r.mean)


class LeaderboardInput(ToolInput):
    refs: list[str] | None = Field(None, description="CV result refs (train_cv/baseline). Default: all.")


class LeaderboardRow(Row):
    rank: int
    ref: str
    family: str
    params: dict[str, ParamValue]
    mean: float | None
    std: float | None
    train_mean: float | None
    within_one_se_of_best: bool
    fit_seconds: float
    n_features_out: int


class LeaderboardOutput(ToolOutput):
    metric: str
    higher_is_better: bool
    scheme: str
    cv_fingerprint: str
    best_ref: str  # best raw CV mean
    best_family: str
    best_mean: float | None
    dummy_mean: float | None
    best_margin_over_dummy: float | None
    selected_ref: str  # the model to carry forward: one-standard-error rule toward the simpler model
    selected_family: str
    selected_mean: float | None
    selection_reason: str
    rows: list[LeaderboardRow]


# Simplicity order used ONLY to break ties inside one standard error (documented convention, not a score).
COMPLEXITY: dict[str, int] = {"dummy": 0, "linear": 1, "random_forest": 2, "lightgbm": 3, "xgboost": 3}


def select_model(ranked: list[CVResult]) -> tuple[CVResult, str]:
    """The model to carry forward: best by CV, then the one-standard-error rule toward the simpler model.

    Every non-dummy model whose mean is within one standard error (best.std / sqrt(folds)) of the best is a
    tie; among ties the least complex family wins (``COMPLEXITY``), then the better CV mean. The family is
    never restricted: a linear model that ties or wins is chosen, and the explainer adapts to it.
    """
    pool = [r for r in ranked if r.family != "dummy"] or ranked
    best = pool[0]
    se = best.std / np.sqrt(len(best.fold_scores))
    ties = [r for r in pool if abs(r.mean - best.mean) <= se]
    chosen = min(ties, key=lambda r: (COMPLEXITY.get(r.family, 9), pool.index(r)))
    if chosen is best:
        why = f"{best.family} has the best CV {best.metric}"
        if len(ties) > 1:
            why += f"; the {len(ties) - 1} model(s) within one SE are not simpler"
    else:
        why = (
            f"{chosen.family} is within one standard error of the best ({best.family}), so the simpler "
            f"model is preferred"
        )
    return chosen, why + "."


@tool()
def leaderboard(ctx: ToolContext, inp: LeaderboardInput) -> LeaderboardOutput:
    """Rank CV results by the primary metric (mean +/- std across folds) and select the model to carry
    forward.

    All results must share the metric and the exact same folds. ``within_one_se_of_best`` marks models whose
    mean is within one standard error (std / sqrt(folds)) of the winner: a tie, not a loss. ``selected_*`` is
    the best model by CV, replaced by a simpler one when it is within one standard error (the model family is
    never restricted).
    """
    ranked = ranked_results(ctx, inp.refs)
    hib = ranked[0].higher_is_better
    best = ranked[0]
    se = best.std / np.sqrt(len(best.fold_scores))
    rows = [
        LeaderboardRow(
            rank=i + 1,
            ref=r.ref,
            family=r.family,
            params={k: v for k, v in r.params.items()},
            mean=finite(r.mean),
            std=finite(r.std),
            train_mean=finite(r.train_mean),
            within_one_se_of_best=bool(abs(r.mean - best.mean) <= se),
            fit_seconds=round(r.fit_seconds, 3),
            n_features_out=r.n_features_out,
        )
        for i, r in enumerate(ranked)
    ]
    dummy = next((r for r in ranked if r.family == "dummy"), None)
    margin = None
    if dummy is not None:
        margin = (best.mean - dummy.mean) if hib else (dummy.mean - best.mean)
    ties = sum(1 for r in rows[1:] if r.within_one_se_of_best)
    chosen, why = select_model(ranked)
    return LeaderboardOutput(
        summary=f"Best by {best.metric}: {best.family} ({_fmt(best)})"
        + (f", {margin:.4f} better than the dummy baseline" if margin is not None else "")
        + (f"; {ties} other model(s) within one standard error." if ties else ".")
        + f" Selected: {chosen.family} ({chosen.ref}); {why}",
        selected_ref=chosen.ref,
        selected_family=chosen.family,
        selected_mean=finite(chosen.mean),
        selection_reason=why,
        metric=best.metric,
        higher_is_better=hib,
        scheme=best.plan.scheme,
        cv_fingerprint=best.plan.fingerprint,
        best_ref=best.ref,
        best_family=best.family,
        best_mean=finite(best.mean),
        dummy_mean=finite(dummy.mean) if dummy else None,
        best_margin_over_dummy=finite(margin),
        rows=rows,
    )


# ---- refit on all of train ----------------------------------------------------------------------------
def refit_full(prep: Prepared, res: CVResult) -> Pipeline:
    """Fit the chosen configuration (features + model) on ALL train rows. Train data only."""
    pipe, est, _ = build_parts(prep, res.family, res.params, res.spec)
    full = Pipeline([("features", pipe), ("model", est)])
    full.fit(prep.X[res.input_columns], prep.y)
    return full


# ---- final holdout evaluation -------------------------------------------------------------------------
class FinalEvalInput(ToolInput):
    cv_ref: str = Field(description="Ref of the chosen train_cv result. Its config is refit on all of train.")
    require_critic_signoff: bool = Field(
        False,
        description="The Principal sets this True once the Critic agent exists (RunState.critic_signoff).",
    )


class MetricPair(Row):
    metric: str
    cv_mean: float | None
    cv_std: float | None
    test: float | None


class FinalEvalOutput(ToolOutput):
    cv_ref: str
    family: str
    params: dict[str, ParamValue]
    spec_id: str
    metric: str
    higher_is_better: bool
    n_train: int
    n_test: int
    cv_mean: float | None
    cv_std: float | None
    test_score: float | None
    delta: float | None  # test - cv mean
    within_cv_noise: bool  # |delta| <= 2 x fold std
    metrics: list[MetricPair]
    note: str


@tool()
def final_holdout_evaluation(ctx: ToolContext, inp: FinalEvalInput) -> FinalEvalOutput:
    """Refit the chosen pipeline on ALL of train, score it ONCE on the held-out test split, report both.

    The test split is opened only here, inside ``step_scope(final_evaluation)``, via
    ``load_test_for_final_eval``. A second call (even from a new process) raises ``HeldOutAccessError``.
    Nothing is tuned or selected using the test score.
    """
    ctx.require_train("final_holdout_evaluation")
    if ctx.state is None or ctx.paths is None:
        raise RuntimeError(
            "Final evaluation needs a persisted run (state + split); use ToolContext.from_run."
        )
    state = ctx.state
    if inp.require_critic_signoff and not state.critic_signoff:
        raise HeldOutAccessError("The critic has not signed off; final evaluation is not allowed yet.")
    if state.dataset.split is not None and state.dataset.split.final_eval_done:
        raise HeldOutAccessError("The held-out test split was already used; final evaluation runs once.")
    res = get_cv(ctx, inp.cv_ref)
    prep = prepare(ctx, res.metric)
    # Refit BEFORE opening the test split, so a failure here never burns the single allowed read.
    model = refit_full(prep, res)

    with step_scope(StepKind.final_evaluation):
        test_df = load_test_for_final_eval(state, ctx.paths.root)
    names = prep.feature_names_in
    Xte = to_model_frame(test_df, names, prep.types)[res.input_columns]
    if prep.classes is not None:
        lookup = {c: i for i, c in enumerate(prep.classes)}
        raw = test_df[prep.target].cast(pl.String).to_list()
        unseen = sorted({str(v) for v in raw if v not in lookup})
        if unseen:
            raise ValueError(f"Test target has classes never seen in train: {unseen}")
        yte = np.array([lookup[v] for v in raw], dtype=int)
    else:
        yte = test_df[prep.target].cast(pl.Float64).to_numpy().astype(float)

    # the fitted pipeline stays in memory for save_final_model (same process); it was fit on train only
    ctx.cache[f"final_model:{ctx.current_output_id}"] = model
    final = model.named_steps["model"]
    Xt = model.named_steps["features"].transform(Xte)
    label, pv = predict_parts(final, Xt, prep.task_type, res.family)
    test_scores = score_parts(prep.task_type, prep.metric_names, yte, label, pv, prep.n_classes)
    pairs = [
        MetricPair(
            metric=m,
            cv_mean=finite(res.metrics_mean.get(m)),
            cv_std=finite(res.metrics_std.get(m)),
            test=finite(test_scores.get(m)),
        )
        for m in prep.metric_names
    ]
    t, cv_mean, cv_std = test_scores[prep.metric], res.mean, res.std
    delta = t - cv_mean
    noise = bool(abs(delta) <= 2 * cv_std)
    return FinalEvalOutput(
        summary=(
            f"Held-out {prep.metric}: {t:.4f} vs CV {cv_mean:.4f} +/- {cv_std:.4f} "
            f"(difference {delta:+.4f}, {'within' if noise else 'outside'} two fold standard deviations)."
        ),
        cv_ref=res.ref,
        family=res.family,
        params={k: v for k, v in res.params.items()},
        spec_id=res.spec.spec_id,
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        n_train=len(prep.y),
        n_test=int(test_df.height),
        cv_mean=finite(cv_mean),
        cv_std=finite(cv_std),
        test_score=finite(t),
        delta=finite(delta),
        within_cv_noise=noise,
        metrics=pairs,
        note="The test split was read once for this call and is now closed; nothing was tuned on it.",
    )
