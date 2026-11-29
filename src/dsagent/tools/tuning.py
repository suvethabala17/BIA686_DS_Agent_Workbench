"""Tuning diagnostics: "how many trees, how deep, how many leaves", with the evidence.

- ``validation_curve``: train AND CV score (with std bands) as one of n_estimators / max_depth / num_leaves
  varies; the recommended point is marked on the chart.
- ``learning_curve``: score vs. training-set size (train vs. CV).
- ``recommend_from_curve``: the deterministic one-standard-error rule. Pick the SIMPLEST setting whose CV
score is
  within one standard error of the best. The reason is written in plain words from tool numbers.
- ``overfit_gap``: train vs. CV gap with a severity level.
- ``optuna_search`` / ``optuna_plots``: a small seeded Optuna study (<= 30 trials, timeout, pruning), CV on
train only.

Everything runs on the TRAIN split with the shared seeded folds from ``tools.modeling``. No LLM, no test
split.
Numbers in every ``summary`` / ``reason`` are formatted here from computed values, never written by an agent.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any, Literal

import numpy as np
import optuna
import plotly.graph_objects as go
from pydantic import Field
from sklearn.base import clone

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, finite, tool
from dsagent.tools import charts as C
from dsagent.tools.common import Row
from dsagent.tools.features import FeatureSpec
from dsagent.tools.modeling import (
    ParamValue,
    Prepared,
    build_parts,
    cross_validate,
    get_cv,
    make_estimator,
    mean_std,
    predict_parts,
    prepare,
    register,
    score_parts,
)

logger = logging.getLogger("dsagent.tools.tuning")

Param = Literal["n_estimators", "max_depth", "num_leaves"]
TuneFamily = Literal["random_forest", "lightgbm", "xgboost"]
DEFAULT_GRIDS: dict[str, list[int]] = {
    "n_estimators": [25, 50, 100, 150, 200, 300, 400, 600],
    "max_depth": [1, 2, 3, 4, 5, 6, 8, 10, 12],
    "num_leaves": [4, 8, 16, 31, 63, 127],
}
SUPPORTED: dict[str, tuple[str, ...]] = {
    "lightgbm": ("n_estimators", "max_depth", "num_leaves"),
    "xgboost": ("n_estimators", "max_depth"),
    "random_forest": ("n_estimators", "max_depth"),
}
MAX_TRIALS = 30


# ---- the one-standard-error rule ----------------------------------------------------------------------
class Recommendation(Row):
    param: str
    metric: str
    higher_is_better: bool
    best_value: float
    best_score: float
    best_se: float  # std across folds / sqrt(folds), at the best value
    recommended_value: float
    recommended_score: float
    threshold: float  # the worst score still "as good as the best" under the rule
    chose_simpler: bool
    best_is_grid_edge: bool  # best value is the largest one tried: the curve may still be improving
    reason: str


def _num(x: float) -> str:
    return f"{x:g}"


def one_se_rule(
    param: str,
    values: list[float],
    cv_mean: list[float],
    cv_std: list[float],
    n_folds: int,
    higher_is_better: bool,
    metric: str,
) -> Recommendation:
    """Pick the simplest (smallest) value whose CV score is within one standard error of the best.

    For n_estimators, max_depth and num_leaves a larger value means a more complex model, so "simplest" is the
    smallest value. Ties and NaN scores are handled deterministically (NaN settings are ignored).
    """
    if not (len(values) == len(cv_mean) == len(cv_std)) or len(values) < 2:
        raise ValueError("values, cv_mean and cv_std must have the same length (at least 2).")
    v = np.asarray(values, dtype=float)
    m = np.asarray(cv_mean, dtype=float)
    s = np.asarray(cv_std, dtype=float)
    ok = np.isfinite(m)
    if not ok.any():
        raise ValueError("No finite CV score to choose from.")
    sign = 1.0 if higher_is_better else -1.0
    best_i = min(np.flatnonzero(ok), key=lambda i: (-sign * m[i], v[i]))  # best score, then smaller value
    se = float(s[best_i] / np.sqrt(max(n_folds, 1))) if np.isfinite(s[best_i]) else 0.0
    threshold = float(m[best_i] - sign * se)
    qualifies = [i for i in np.flatnonzero(ok) if sign * m[i] >= sign * threshold - 1e-12]
    rec_i = min(qualifies, key=lambda i: v[i])
    chose_simpler = bool(v[rec_i] < v[best_i])
    edge = bool(v[best_i] == v.max())
    direction = "highest" if higher_is_better else "lowest"
    cmp_word = "or better" if higher_is_better else "or lower"
    if chose_simpler:
        reason = (
            f"The {direction} {metric} is {m[best_i]:.4f}, at {param}={_num(v[best_i])}. Under the "
            f"one-standard-error rule, any setting within {se:.4f} of that ({threshold:.4f} {cmp_word}) is "
            f"as good "
            f"as the best, given fold-to-fold noise. {param}={_num(v[rec_i])} is the simplest such setting "
            f"({metric} {m[rec_i]:.4f}), so use it: larger values cost more (complexity or data) without a "
            f"clear gain."
        )
    elif edge:
        reason = (
            f"The best {metric} is {m[best_i]:.4f}, at {param}={_num(v[best_i])}, the largest value tried, "
            f"and no "
            f"smaller value is within one standard error ({se:.4f}) of it. The curve may still be improving: "
            f"try larger values before settling."
        )
    else:
        reason = (
            f"The best {metric} is {m[best_i]:.4f}, at {param}={_num(v[best_i])}. No smaller setting scores "
            f"within one standard error ({se:.4f}; {threshold:.4f} {cmp_word}) of it, so the best value is "
            f"also "
            f"the recommended one."
        )
        if v[best_i] == v.min() and v[best_i] > 1:  # 1 is the floor for depth / leaves / trees
            reason += (
                f" It is the smallest value tried, so values below {_num(v[best_i])} may do as well or "
                f"better."
            )
    return Recommendation(
        param=param,
        metric=metric,
        higher_is_better=higher_is_better,
        best_value=float(v[best_i]),
        best_score=float(m[best_i]),
        best_se=se,
        recommended_value=float(v[rec_i]),
        recommended_score=float(m[rec_i]),
        threshold=threshold,
        chose_simpler=chose_simpler,
        best_is_grid_edge=edge,
        reason=reason,
    )


class RecommendInput(ToolInput):
    param: str
    values: list[float] = Field(min_length=2)
    cv_mean: list[float] = Field(min_length=2, description="CV score at each value, from validation_curve.")
    cv_std: list[float] = Field(min_length=2, description="Std across folds at each value.")
    n_folds: int = Field(ge=2)
    higher_is_better: bool
    metric: str = "score"


class RecommendOutput(Recommendation, ToolOutput):
    pass


@tool()
def recommend_from_curve(ctx: ToolContext, inp: RecommendInput) -> RecommendOutput:
    """Deterministic one-standard-error rule on a validation curve: the simplest setting within one standard
    error of the best CV score. States the recommended value, the best value and the reason in plain words."""
    rec = one_se_rule(
        inp.param, inp.values, inp.cv_mean, inp.cv_std, inp.n_folds, inp.higher_is_better, inp.metric
    )
    return RecommendOutput(summary=_rec_summary(rec), **rec.model_dump())


def _rec_summary(rec: Recommendation) -> str:
    if rec.chose_simpler:
        return (
            f"Recommended {rec.param}={_num(rec.recommended_value)} (best was {_num(rec.best_value)}): "
            f"{rec.metric} {rec.recommended_score:.4f} vs {rec.best_score:.4f}, within one standard error "
            f"({rec.best_se:.4f})."
        )
    return (
        f"Recommended {rec.param}={_num(rec.recommended_value)}, "
        f"which is also the best ({rec.best_score:.4f})."
    )


# ---- the overfit gap ----------------------------------------------------------------------------------
Severity = Literal["none", "mild", "moderate", "high", "severe"]
_GAP_STEPS_ABS = (0.02, 0.05, 0.10, 0.20)  # score metrics (higher is better): train - cv
_GAP_STEPS_REL = (0.05, 0.15, 0.30, 0.60)  # error metrics (lower is better): (cv - train) / |cv|
_LEVELS: tuple[Severity, ...] = ("none", "mild", "moderate", "high", "severe")


class GapAssessment(Row):
    metric: str
    train_score: float
    cv_score: float
    cv_std: float | None
    gap: float  # positive = the model does better on the data it trained on
    relative_gap: float | None  # for error metrics, gap as a share of the CV error
    severity: Severity
    within_cv_noise: bool  # |gap| no larger than one fold std
    explanation: str


def assess_gap(
    train_score: float, cv_score: float, cv_std: float | None, higher_is_better: bool, metric: str
) -> GapAssessment:
    """Train-vs-CV gap and a severity level. Score metrics use the absolute gap (0.02 / 0.05 / 0.10 / 0.20);
    error metrics use the gap relative to the CV error (5% / 15% / 30% / 60%)."""
    gap = (train_score - cv_score) if higher_is_better else (cv_score - train_score)
    rel = None if higher_is_better else gap / max(abs(cv_score), 1e-12)
    x = gap if higher_is_better else rel
    steps = _GAP_STEPS_ABS if higher_is_better else _GAP_STEPS_REL
    level = sum(x >= t for t in steps)  # type: ignore[operator]
    severity = _LEVELS[level]
    noise = bool(cv_std is not None and abs(gap) <= cv_std)
    if severity == "none":
        text = f"Train {metric} {train_score:.4f} vs CV {cv_score:.4f}: no meaningful overfitting."
    else:
        size = f"{gap:.4f}" + (f" ({rel:.0%} of the CV error)" if rel is not None else "")
        text = (
            f"Train {metric} {train_score:.4f} vs CV {cv_score:.4f}: a gap of {size}, severity {severity}. "
            "The model fits its training rows much better than new rows; fewer trees, shallower trees, fewer "
            "leaves or stronger regularization usually help."
        )
    return GapAssessment(
        metric=metric,
        train_score=train_score,
        cv_score=cv_score,
        cv_std=cv_std,
        gap=gap,
        relative_gap=rel,
        severity=severity,
        within_cv_noise=noise,
        explanation=text,
    )


class OverfitGapInput(ToolInput):
    cv_ref: str | None = Field(None, description="Ref of a train_cv result (preferred).")
    train_score: float | None = None
    cv_score: float | None = None
    cv_std: float | None = None
    metric: str | None = None
    higher_is_better: bool | None = None


class OverfitGapOutput(GapAssessment, ToolOutput):
    pass


@tool()
def overfit_gap(ctx: ToolContext, inp: OverfitGapInput) -> OverfitGapOutput:
    """Train-vs-CV gap with a severity level (none / mild / moderate / high / severe).

    Give ``cv_ref`` (a train_cv result), or the scores plus ``metric`` and ``higher_is_better``.
    """
    if inp.cv_ref is not None:
        r = get_cv(ctx, inp.cv_ref)
        a = assess_gap(r.train_mean, r.mean, r.std, r.higher_is_better, r.metric)
    else:
        need = (inp.train_score, inp.cv_score, inp.metric, inp.higher_is_better)
        if any(x is None for x in need):
            raise ValueError("Give cv_ref, or train_score, cv_score, metric and higher_is_better.")
        a = assess_gap(inp.train_score, inp.cv_score, inp.cv_std, inp.higher_is_better, inp.metric)  # type: ignore[arg-type]
    return OverfitGapOutput(summary=a.explanation, **a.model_dump())


# ---- chart helpers ------------------------------------------------------------------------------------
def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _band(fig: go.Figure, x, mean, std, color: str, name: str, dash: str | None = None) -> None:
    m, s = np.asarray(mean, float), np.asarray(std, float)
    s = np.nan_to_num(s)
    fig.add_trace(
        go.Scatter(
            x=list(x) + list(x)[::-1],
            y=(m + s).tolist() + (m - s).tolist()[::-1],
            fill="toself",
            fillcolor=_rgba(color, 0.18),
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(x),
            y=m.tolist(),
            mode="lines+markers",
            name=name,
            line={"color": color, "dash": dash or "solid"},
            marker={"size": 6},
        )
    )


def curve_figure(
    title: str,
    xlabel: str,
    x: list[float],
    train_mean: list[float],
    train_std: list[float],
    cv_mean: list[float],
    cv_std: list[float],
    metric: str,
    higher_is_better: bool,
    rec: Recommendation,
) -> dict:
    """Train and CV curves with std bands; the recommended point (star + dashed line) and the best point."""
    fig = go.Figure()
    _band(fig, x, train_mean, train_std, C.PALETTE["orange"], "train", "dot")
    _band(fig, x, cv_mean, cv_std, C.PRIMARY, "cross-validation")
    fig.add_vline(x=rec.recommended_value, line={"color": C.ACCENT, "dash": "dash", "width": 1.5})
    fig.add_trace(
        go.Scatter(
            x=[rec.recommended_value],
            y=[rec.recommended_score],
            mode="markers+text",
            name=f"recommended ({_num(rec.recommended_value)})",
            marker={"symbol": "star", "size": 16, "color": C.ACCENT, "line": {"width": 1, "color": "#000"}},
            text=[f"recommended: {_num(rec.recommended_value)}"],
            textposition="top center" if higher_is_better else "bottom center",
            textfont={"color": C.ACCENT},
        )
    )
    if rec.best_value != rec.recommended_value:
        fig.add_trace(
            go.Scatter(
                x=[rec.best_value],
                y=[rec.best_score],
                mode="markers",
                name=f"best ({_num(rec.best_value)})",
                marker={
                    "symbol": "diamond-open",
                    "size": 12,
                    "color": C.PALETTE["black"],
                    "line": {"width": 2},
                },
            )
        )
    arrow = "higher is better" if higher_is_better else "lower is better"
    C._layout(fig, title, xlabel, f"{metric} ({arrow})")
    fig.update_layout(
        legend={"orientation": "h", "y": -0.25}, height=420, margin={"l": 60, "r": 20, "t": 50, "b": 90}
    )
    return C.fig_json(fig)


# ---- validation_curve ---------------------------------------------------------------------------------
class ValidationCurveInput(ToolInput):
    family: TuneFamily
    param: Param
    values: list[int] | None = Field(None, description="Grid to try. Default: a sensible grid for the param.")
    params: dict[str, ParamValue] = Field(default_factory=dict, description="Other fixed hyperparameters.")
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    metric: str | None = None
    folds: int | None = Field(None, ge=2, le=10)
    seed: int | None = None


class ValidationCurveOutput(ToolOutput):
    family: str
    param: str
    values: list[int]
    metric: str
    higher_is_better: bool
    folds: int
    scheme: str
    base_params: dict[str, ParamValue]
    train_mean: list[float | None]
    train_std: list[float | None]
    cv_mean: list[float | None]
    cv_std: list[float | None]
    cv_se: list[float | None]
    recommendation: Recommendation
    overfit_at_recommended: GapAssessment
    notes: list[str]
    figure: dict
    seconds: float


def _predict_n(model: Any, family: str, Xt: np.ndarray, task: Any, n: int):
    """Predict with only the first ``n`` trees/rounds of an already fitted ensemble (no refit)."""
    if family in ("lightgbm", "xgboost"):
        return predict_parts(model, Xt, task, family, n_iter=n)
    sub = copy.copy(model)  # random forest: average over the first n trees
    sub.estimators_ = model.estimators_[:n]
    sub.n_estimators = n
    return predict_parts(sub, Xt, task, family)


def _primary(prep: Prepared, y: np.ndarray, label, pv) -> float:
    return score_parts(prep.task_type, [prep.metric], y, label, pv, prep.n_classes)[prep.metric]


def _curve_scores(
    prep: Prepared,
    family: str,
    base: dict[str, Any],
    spec: FeatureSpec,
    param: str,
    values: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """(train, cv) primary-metric scores, shape (len(values), folds). Features are fitted once per fold."""
    pipe, _, res = build_parts(prep, family, base, spec)
    X_in = prep.X[res.input_columns]
    nf, k = prep.plan.n_folds, prep.n_classes
    tr_s = np.full((len(values), nf), np.nan)
    te_s = np.full((len(values), nf), np.nan)
    for f, (tr, te) in enumerate(prep.plan.splits):
        if k and len(np.unique(prep.y[tr])) < k:
            continue
        p = clone(pipe)
        Xt_tr = p.fit_transform(X_in.iloc[tr], prep.y[tr])
        Xt_te = p.transform(X_in.iloc[te])
        if param == "n_estimators":  # one fit at the largest size, then predict with the first n trees
            m = make_estimator(
                family, {**base, "n_estimators": max(values)}, prep.task_type, prep.seed, prep.n_jobs
            )
            m.fit(Xt_tr, prep.y[tr])
            for i, v in enumerate(values):
                tr_s[i, f] = _primary(prep, prep.y[tr], *_predict_n(m, family, Xt_tr, prep.task_type, v))
                te_s[i, f] = _primary(prep, prep.y[te], *_predict_n(m, family, Xt_te, prep.task_type, v))
        else:
            for i, v in enumerate(values):
                m = make_estimator(family, {**base, param: v}, prep.task_type, prep.seed, prep.n_jobs)
                m.fit(Xt_tr, prep.y[tr])
                tr_s[i, f] = _primary(prep, prep.y[tr], *predict_parts(m, Xt_tr, prep.task_type, family))
                te_s[i, f] = _primary(prep, prep.y[te], *predict_parts(m, Xt_te, prep.task_type, family))
    return tr_s, te_s


def _stats(a: np.ndarray) -> tuple[list[float], list[float]]:
    ms = [mean_std(list(row)) for row in a]
    return [m for m, _ in ms], [s for _, s in ms]


def _validate_grid(family: str, param: str, values: list[int] | None) -> list[int]:
    if param not in SUPPORTED[family]:
        raise ValueError(f"{family} does not support a {param} curve (supported: {SUPPORTED[family]}).")
    grid = sorted(set(values if values else DEFAULT_GRIDS[param]))
    if len(grid) < 2 or len(grid) > 12 or grid[0] < 1:
        raise ValueError("Give between 2 and 12 distinct positive integer values.")
    return grid


@tool()
def validation_curve(ctx: ToolContext, inp: ValidationCurveInput) -> ValidationCurveOutput:
    """CV and train score as ``n_estimators`` / ``max_depth`` / ``num_leaves`` varies (TRAIN, shared folds).

    Shows where more trees / depth / leaves stop helping and where they start to overfit. Applies the
    one-standard-error rule and marks the recommended value on the returned Plotly chart.
    """
    t0 = time.perf_counter()
    values = _validate_grid(inp.family, inp.param, inp.values)
    prep = prepare(ctx, inp.metric, inp.folds, inp.seed)
    tr_s, te_s = _curve_scores(prep, inp.family, dict(inp.params), inp.spec, inp.param, values)
    tr_m, tr_sd = _stats(tr_s)
    cv_m, cv_sd = _stats(te_s)
    n_ok = int(np.isfinite(te_s).any(axis=0).sum())
    rec = one_se_rule(inp.param, values, cv_m, cv_sd, n_ok, prep.higher_is_better, prep.metric)
    ri = values.index(int(rec.recommended_value))
    gap = assess_gap(tr_m[ri], cv_m[ri], cv_sd[ri], prep.higher_is_better, prep.metric)
    notes: list[str] = []
    if inp.family == "lightgbm" and inp.param == "max_depth":
        leaves = int(inp.params.get("num_leaves", 31))
        notes.append(
            f"num_leaves={leaves} caps tree size, so depths above {int(np.ceil(np.log2(leaves)))} cannot add "
            "leaves: the curve flattens there by construction."
        )
    if inp.family == "lightgbm" and inp.param == "num_leaves" and "max_depth" in inp.params:
        notes.append(f"max_depth={inp.params['max_depth']} also limits leaves to 2**max_depth.")
    if n_ok < prep.plan.n_folds:
        notes.append(
            f"{prep.plan.n_folds - n_ok} fold(s) were skipped (a class was missing from training rows)."
        )
    title = f"{inp.family}: {prep.metric} vs {inp.param}"
    fig = curve_figure(
        title, inp.param, values, tr_m, tr_sd, cv_m, cv_sd, prep.metric, prep.higher_is_better, rec
    )
    se = [None if not np.isfinite(s) else finite(s / np.sqrt(max(n_ok, 1))) for s in cv_sd]
    return ValidationCurveOutput(
        summary=_rec_summary(rec) + f" Overfit gap at that setting: {gap.severity}.",
        family=inp.family,
        param=inp.param,
        values=values,
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        folds=n_ok,
        scheme=prep.plan.scheme,
        base_params=dict(inp.params),
        train_mean=[finite(x) for x in tr_m],
        train_std=[finite(x) for x in tr_sd],
        cv_mean=[finite(x) for x in cv_m],
        cv_std=[finite(x) for x in cv_sd],
        cv_se=se,
        recommendation=rec,
        overfit_at_recommended=gap,
        notes=notes,
        figure=fig,
        seconds=round(time.perf_counter() - t0, 2),
    )


# ---- learning_curve -----------------------------------------------------------------------------------
class LearningCurveInput(ToolInput):
    family: TuneFamily | Literal["linear"] = "lightgbm"
    params: dict[str, ParamValue] = Field(default_factory=dict)
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    fractions: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    metric: str | None = None
    folds: int | None = Field(None, ge=2, le=10)
    seed: int | None = None


class LearningCurveOutput(ToolOutput):
    family: str
    metric: str
    higher_is_better: bool
    folds: int
    fractions: list[float]
    n_train_rows: list[int]  # mean training rows per point
    train_mean: list[float | None]
    train_std: list[float | None]
    cv_mean: list[float | None]
    cv_std: list[float | None]
    data_size_recommendation: Recommendation  # smallest size within one SE of the best
    still_improving: bool
    verdict: str
    overfit_at_full_size: GapAssessment
    figure: dict


@tool()
def learning_curve(ctx: ToolContext, inp: LearningCurveInput) -> LearningCurveOutput:
    """Score vs. training-set size, train vs. CV (TRAIN only). Tells you whether more data would help.

    Each fold trains on nested seeded subsets of its training rows (the most recent rows when the folds are
    time-ordered) and is always scored on that fold's untouched held-out rows.
    """
    fr = sorted(set(inp.fractions))
    if len(fr) < 2 or fr[0] <= 0 or fr[-1] > 1:
        raise ValueError("fractions must be 2+ distinct values in (0, 1].")
    prep = prepare(ctx, inp.metric, inp.folds, inp.seed)
    pipe, est, res = build_parts(prep, inp.family, dict(inp.params), inp.spec)
    X_in = prep.X[res.input_columns]
    k, nf = prep.n_classes, prep.plan.n_folds
    rng = np.random.default_rng(prep.seed)
    tr_s = np.full((len(fr), nf), np.nan)
    te_s = np.full((len(fr), nf), np.nan)
    sizes = np.full((len(fr), nf), np.nan)
    for f, (tr, te) in enumerate(prep.plan.splits):
        timed = prep.plan.scheme == "time_series"
        # time-ordered folds: use the most recent rows; otherwise a seeded permutation (nested prefixes)
        order = tr[np.argsort(prep.plan.time_rank[tr])] if timed else rng.permutation(tr)
        for i, frac in enumerate(fr):
            m = min(max(int(round(len(tr) * frac)), 20), len(tr))
            sub = np.sort(order[-m:] if timed else order[:m])
            if k and len(np.unique(prep.y[sub])) < k:
                continue
            p, mdl = clone(pipe), clone(est)
            Xs = p.fit_transform(X_in.iloc[sub], prep.y[sub])
            mdl.fit(Xs, prep.y[sub])
            tr_s[i, f] = _primary(prep, prep.y[sub], *predict_parts(mdl, Xs, prep.task_type, inp.family))
            te_s[i, f] = _primary(
                prep, prep.y[te], *predict_parts(mdl, p.transform(X_in.iloc[te]), prep.task_type, inp.family)
            )
            sizes[i, f] = len(sub)
    tr_m, tr_sd = _stats(tr_s)
    cv_m, cv_sd = _stats(te_s)
    n_rows = [int(round(float(np.nanmean(sizes[i])))) for i in range(len(fr))]
    n_ok = int(np.isfinite(te_s).any(axis=0).sum())
    rec = one_se_rule("training_rows", n_rows, cv_m, cv_sd, n_ok, prep.higher_is_better, prep.metric)
    sign = 1.0 if prep.higher_is_better else -1.0
    last_gain = sign * (cv_m[-1] - cv_m[-2])
    se_last = cv_sd[-1] / np.sqrt(max(n_ok, 1))
    improving = bool(last_gain > se_last)
    gap = assess_gap(tr_m[-1], cv_m[-1], cv_sd[-1], prep.higher_is_better, prep.metric)
    verdict = (
        f"Going from {n_rows[-2]} to {n_rows[-1]} training rows changed CV {prep.metric} by "
        f"{cv_m[-1] - cv_m[-2]:+.4f} (one standard error is {se_last:.4f}): "
        + (
            "the CV score is still improving, so more data would likely help."
            if improving
            else "the curve has flattened, so more data is unlikely to help much."
        )
        + f" The smallest size within one standard error of the best is {int(rec.recommended_value)} rows."
    )
    fig = curve_figure(
        f"{inp.family}: learning curve",
        "training rows",
        n_rows,
        tr_m,
        tr_sd,
        cv_m,
        cv_sd,
        prep.metric,
        prep.higher_is_better,
        rec,
    )
    return LearningCurveOutput(
        summary=verdict,
        family=inp.family,
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        folds=n_ok,
        fractions=fr,
        n_train_rows=n_rows,
        train_mean=[finite(x) for x in tr_m],
        train_std=[finite(x) for x in tr_sd],
        cv_mean=[finite(x) for x in cv_m],
        cv_std=[finite(x) for x in cv_sd],
        data_size_recommendation=rec,
        still_improving=improving,
        verdict=verdict,
        overfit_at_full_size=gap,
        figure=fig,
    )


# ---- optuna_search ------------------------------------------------------------------------------------
def suggest_params(trial: optuna.Trial, family: str) -> dict[str, Any]:
    """The (small, CPU-friendly) search space per family."""
    if family == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 128, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if family == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=10),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    raise ValueError(f"No search space for {family!r}.")


class OptunaSearchInput(ToolInput):
    family: TuneFamily
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    n_trials: int = Field(15, ge=1, le=MAX_TRIALS, description="At most 30 (also capped by config).")
    timeout_s: int | None = Field(
        None, ge=1, description="Default and ceiling: limits.tuning.optuna_timeout_s."
    )
    metric: str | None = None
    folds: int | None = Field(None, ge=2, le=10)
    seed: int | None = None


class TrialRow(Row):
    number: int
    state: str
    value: float | None  # pruned trials: the running mean over the folds scored before pruning
    folds_scored: int
    params: dict[str, ParamValue]


class OptunaSearchOutput(ToolOutput):
    ref: str  # a CV result for the best params: usable by leaderboard / shap / final evaluation
    family: str
    metric: str
    higher_is_better: bool
    scheme: str
    n_trials_requested: int
    n_complete: int
    n_pruned: int
    timed_out: bool
    best_trial: int
    best_params: dict[str, ParamValue]
    best_cv_mean: float | None
    best_cv_std: float | None
    first_trial_cv_mean: float | None
    trials: list[TrialRow]
    note: str
    seconds: float


@tool()
def optuna_search(ctx: ToolContext, inp: OptunaSearchInput) -> OptunaSearchOutput:
    """Seeded Optuna (TPE) search with median pruning, scored by CV on the TRAIN split only.

    Hard caps: 30 trials (``limits.tuning.optuna_max_trials`` if lower) and
    ``limits.tuning.optuna_timeout_s``.
    The best params are re-scored once with full metrics and stored as a CV result (``ref``).
    """
    t0 = time.perf_counter()
    prep = prepare(ctx, inp.metric, inp.folds, inp.seed)
    n_trials = min(inp.n_trials, MAX_TRIALS, ctx.limits.tuning.optuna_max_trials)
    timeout = min(inp.timeout_s or ctx.limits.tuning.optuna_timeout_s, ctx.limits.tuning.optuna_timeout_s)
    pipe, _, res = build_parts(prep, inp.family, {}, inp.spec)
    X_in = prep.X[res.input_columns]
    k = prep.n_classes
    # Features do not depend on hyperparameters, so fit them once per fold and reuse across trials.
    folds = []
    for tr, te in prep.plan.splits:
        if k and len(np.unique(prep.y[tr])) < k:
            continue
        p = clone(pipe)
        folds.append((tr, te, p.fit_transform(X_in.iloc[tr], prep.y[tr]), p.transform(X_in.iloc[te])))
    if not folds:
        raise ValueError("No usable fold for tuning.")

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, inp.family)
        scores: list[float] = []
        for i, (tr, te, Xtr, Xte) in enumerate(folds):
            m = make_estimator(inp.family, params, prep.task_type, prep.seed, prep.n_jobs)
            m.fit(Xtr, prep.y[tr])
            scores.append(_primary(prep, prep.y[te], *predict_parts(m, Xte, prep.task_type, inp.family)))
            trial.report(float(np.nanmean(scores)), step=i)
            if i < len(folds) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.nanmean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize" if prep.higher_is_better else "minimize",
        sampler=optuna.samplers.TPESampler(seed=prep.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise ValueError("Optuna finished no complete trial (timeout too short?).")
    best = study.best_trial
    oid = ctx.current_output_id or ""
    ctx.cache[f"optuna:{oid}"] = study
    cv = register(ctx, cross_validate(prep, inp.family, dict(best.params), inp.spec, ref=oid))
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    timed_out = len(study.trials) < n_trials
    rows = [
        TrialRow(
            number=t.number,
            state=t.state.name.lower(),
            value=finite(t.value) if t.value is not None else None,
            folds_scored=len(t.intermediate_values),
            params={k_: v for k_, v in t.params.items()},
        )
        for t in study.trials
    ]
    first = finite(done[0].value)
    return OptunaSearchOutput(
        summary=f"Optuna ran {len(study.trials)} trial(s) ({len(done)} complete, {pruned} pruned"
        + (", stopped by the time limit" if timed_out else "")
        + f"); best {prep.metric} = {cv.mean:.4f} +/- {cv.std:.4f} (trial {best.number}); "
        f"first trial {first:.4f}.",
        ref=oid,
        family=inp.family,
        metric=prep.metric,
        higher_is_better=prep.higher_is_better,
        scheme=prep.plan.scheme,
        n_trials_requested=n_trials,
        n_complete=len(done),
        n_pruned=pruned,
        timed_out=timed_out,
        best_trial=best.number,
        best_params={k_: v for k_, v in best.params.items()},
        best_cv_mean=finite(cv.mean),
        best_cv_std=finite(cv.std),
        first_trial_cv_mean=first,
        trials=rows,
        note="The best trial's CV score is optimistic: it is the best of several tries on the same folds. "
        "Treat the held-out test score as the honest number.",
        seconds=round(time.perf_counter() - t0, 2),
    )


# ---- optuna_plots -------------------------------------------------------------------------------------
class OptunaPlotsInput(ToolInput):
    ref: str = Field(description="The ref returned by optuna_search.")


class ImportanceRow(Row):
    param: str
    importance: float


class OptunaPlotsOutput(ToolOutput):
    ref: str
    importances: list[ImportanceRow]
    importance_note: str | None = None
    history_figure: dict
    importance_figure: dict | None


@tool()
def optuna_plots(ctx: ToolContext, inp: OptunaPlotsInput) -> OptunaPlotsOutput:
    """Optimization history and parameter importances of a finished study, as Plotly JSON."""
    study: optuna.Study | None = ctx.cache.get(f"optuna:{inp.ref}")
    if study is None:
        raise KeyError(f"No Optuna study {inp.ref!r} in memory; run optuna_search again.")
    hib = study.direction == optuna.study.StudyDirection.MAXIMIZE
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED and t.intermediate_values]
    vals = [t.value for t in complete]
    run = np.maximum.accumulate(vals) if hib else np.minimum.accumulate(vals)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[t.number for t in complete],
            y=vals,
            mode="markers",
            name="trial",
            marker={"color": C.PRIMARY, "size": 8},
        )
    )
    if pruned:
        fig.add_trace(
            go.Scatter(
                x=[t.number for t in pruned],
                y=[list(t.intermediate_values.values())[-1] for t in pruned],
                mode="markers",
                name="pruned (last partial score)",
                marker={
                    "color": C.NEUTRALS["white"],
                    "size": 8,
                    "line": {"color": C.PALETTE["orange"], "width": 2},
                },
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[t.number for t in complete],
            y=run.tolist(),
            mode="lines",
            name="best so far",
            line={"color": C.ACCENT, "shape": "hv"},
        )
    )
    bt = study.best_trial
    fig.add_trace(
        go.Scatter(
            x=[bt.number],
            y=[bt.value],
            mode="markers",
            name=f"best (trial {bt.number})",
            marker={"symbol": "star", "size": 15, "color": C.ACCENT, "line": {"width": 1, "color": "#000"}},
        )
    )
    C._layout(
        fig, "Optuna optimization history", "trial", f"CV score ({'higher' if hib else 'lower'} is better)"
    )
    fig.update_layout(
        legend={"orientation": "h", "y": -0.25}, height=400, margin={"l": 60, "r": 20, "t": 50, "b": 90}
    )

    imps: list[ImportanceRow] = []
    imp_fig = None
    note = None
    try:
        raw = optuna.importance.get_param_importances(study)
        imps = [ImportanceRow(param=p, importance=float(v)) for p, v in raw.items()]
        order = imps[::-1]
        f2 = go.Figure(
            go.Bar(
                x=[r.importance for r in order],
                y=[r.param for r in order],
                orientation="h",
                marker_color=C.PRIMARY,
            )
        )
        C._layout(f2, "Hyperparameter importance (fANOVA)", "relative importance", None)
        f2.update_yaxes(type="category")
        imp_fig = C.fig_json(f2)
    except Exception as exc:  # noqa: BLE001 - too few complete trials, constant params, etc.
        note = f"Parameter importances unavailable ({type(exc).__name__}): too few complete trials?"
    return OptunaPlotsOutput(
        summary=f"Optimization history of {len(study.trials)} trials"
        + (f"; most important parameter: {imps[0].param} ({imps[0].importance:.2f})." if imps else "."),
        ref=inp.ref,
        importances=imps,
        importance_note=note,
        history_figure=C.fig_json(fig),
        importance_figure=imp_fig,
    )
