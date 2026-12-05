"""Explainability: the right explainer per model family, and permutation importance when SHAP cannot run.

- Tree models (random forest, LightGBM, XGBoost): ``shap.TreeExplainer``.
- Linear models (logistic / ridge): exact interventional SHAP, ``coef * (x - mean(x_train))``. This is what
  ``shap.LinearExplainer`` computes with independent features (a test checks they agree), without its
  version-dependent quirks.
- ``shap_global``: refit the chosen configuration on all of TRAIN, explain a seeded sample of at most
  ``limits.explain.shap_max_rows`` train rows, and rank features by mean |SHAP|.
- ``shap_local``: contributions for ``k`` rows, each explained by the CV fold model that did NOT train on
that row
  (an out-of-fold explanation). The output holds feature names, SHAP values and the decoded class names /
  probabilities only: no raw rows, no feature values. Probabilities are never compared with encoded labels.

The SHAP matrices stay in memory (``ctx.cache``) so the chart tools (``charts.shap_bar`` /
``shap_beeswarm``) can
draw them; they are never written to tool outputs or shown to agents. Held-out test split: never touched.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass

import numpy as np
import shap
from pydantic import Field
from sklearn.base import clone

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, finite, tool
from dsagent.tools.common import Row, sample_rows
from dsagent.tools.features import feature_names
from dsagent.tools.modeling import (
    build_parts,
    fit_fold,
    get_cv,
    predict_parts,
    prepare,
    refit_full,
    score_parts,
)

logger = logging.getLogger("dsagent.tools.explain")

TREE_FAMILIES = ("random_forest", "lightgbm", "xgboost")


@dataclass
class ShapResult:
    """In-memory SHAP matrices for the chart tools."""

    values: np.ndarray  # (n_rows, n_features)
    features: np.ndarray  # transformed feature values for the same rows (colors in the beeswarm)
    names: list[str]
    class_label: str | None
    base_value: float
    seed: int


def _linear_explain(
    model, Xt: np.ndarray, background: np.ndarray, class_index: int | None
) -> tuple[np.ndarray, float, int | None]:
    """Exact SHAP of a linear model: ``coef * (x - mean(background))``; base = intercept + coef . mean.

    Logistic regression values are in log-odds of the explained class; ridge values are in target units.
    """
    coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
    icpt = np.atleast_1d(np.asarray(model.intercept_, dtype=float))
    ci: int | None
    if hasattr(model, "classes_") and coef.shape[0] == 1:  # binary: one row of weights = the positive class
        ci = 1 if class_index is None else class_index
        if ci not in (0, 1):
            raise ValueError(f"class_index must be 0 or 1 for a binary target, got {ci}.")
        sign = 1.0 if ci == 1 else -1.0
        w, b = sign * coef[0], sign * icpt[0]
    elif hasattr(model, "classes_"):  # multiclass: one row per class
        ci = 0 if class_index is None else class_index
        w, b = coef[ci], icpt[ci]
    else:  # regression
        ci, w, b = None, coef[0], icpt[0]
    mu = np.asarray(background, dtype=float).mean(axis=0)
    return (np.asarray(Xt, dtype=float) - mu) * w, float(b + mu @ w), ci


def _explain(
    model, Xt: np.ndarray, class_index: int | None, family: str, background: np.ndarray | None = None
) -> tuple[np.ndarray, float, int | None]:
    """(n, f) SHAP values for one output, its base value, and the class index used (multiclass/binary RF).

    ``background`` (the transformed TRAIN rows the model was fit on) is needed for linear models."""
    if family == "linear":
        return _linear_explain(model, Xt, background if background is not None else Xt, class_index)
    ex = shap.TreeExplainer(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # shap warns about its own list-vs-array output change
        vals = ex.shap_values(Xt, check_additivity=False)
    if isinstance(vals, list):  # older shap: one array per class
        vals = np.stack(vals, axis=-1)
    vals = np.asarray(vals, dtype=float)
    base = np.atleast_1d(np.asarray(ex.expected_value, dtype=float))
    if vals.ndim == 3:
        ci = class_index if class_index is not None else (1 if vals.shape[2] == 2 else 0)
        return vals[:, :, ci], float(base[ci if base.size > 1 else 0]), ci
    return vals, float(base[0]), None


def _explainable(family: str) -> str:
    """Name of the explainer for ``family`` ("tree" | "linear"); the dummy baseline has nothing to explain."""
    if family in TREE_FAMILIES:
        return "tree"
    if family == "linear":
        return "linear"
    raise ValueError(
        f"No explainer for model family {family!r}; need a tree model {TREE_FAMILIES} or 'linear'."
    )


# ---- shap_global --------------------------------------------------------------------------------------
class ShapGlobalInput(ToolInput):
    cv_ref: str = Field(description="Ref of the chosen train_cv / optuna_search result.")
    max_rows: int | None = Field(
        None, ge=50, description="Default and ceiling: limits.explain.shap_max_rows."
    )
    class_index: int | None = Field(None, ge=0, description="Multiclass: which class to explain (default 0).")
    seed: int | None = None


class FeatureImportance(Row):
    feature: str
    mean_abs_shap: float
    share: float  # of the total mean |SHAP|
    # Pearson correlation between the feature's value and its SHAP value over the sampled rows: positive =
    # higher values push the prediction up, negative = they push it down; None when the feature is constant.
    direction: float | None = None


def _direction(x: np.ndarray, s: np.ndarray) -> float | None:
    """Correlation of a feature's values with its SHAP values (None when either is constant)."""
    if x.size < 3 or float(np.std(x)) < 1e-12 or float(np.std(s)) < 1e-12:
        return None
    return finite(np.corrcoef(x, s)[0, 1])


class ShapGlobalOutput(ToolOutput):
    ref: str  # key for the chart tools (shap_bar / shap_beeswarm)
    cv_ref: str
    family: str
    n_rows: int
    n_features: int
    explainer: str  # "tree" (TreeExplainer) or "linear" (exact coefficients x centered feature values)
    class_label: str | None
    base_value: float | None
    top_feature: str
    top3_share: float
    features: list[FeatureImportance]  # top 30
    seconds: float


@tool()
def shap_global(ctx: ToolContext, inp: ShapGlobalInput) -> ShapGlobalOutput:
    """Global SHAP importance (mean |SHAP|) of the chosen model on a seeded sample of TRAIN rows.

    Tree models use TreeExplainer; linear models use exact coefficients x centered feature values. The model
    is refit on all of train with the chosen configuration. For classification, values are in the model's raw
    score units (log-odds for boosted trees and logistic regression, probability for random forests).
    """
    t0 = time.perf_counter()
    res = get_cv(ctx, inp.cv_ref)
    explainer = _explainable(res.family)
    prep = prepare(ctx, res.metric)
    seed = ctx.seed if inp.seed is None else inp.seed
    cap = ctx.limits.explain.shap_max_rows
    n = min(inp.max_rows or cap, cap)
    full = refit_full(prep, res)
    idx = sample_rows(len(prep.y), n, seed)
    pipe, model = full.named_steps["features"], full.named_steps["model"]
    X_in = prep.X[res.input_columns]
    Xt = np.asarray(pipe.transform(X_in.iloc[idx]), dtype=float)
    bg = np.asarray(pipe.transform(X_in), dtype=float) if explainer == "linear" else None
    vals, base, ci = _explain(model, Xt, inp.class_index, res.family, bg)
    names = feature_names(pipe)
    if prep.task_type == "binary" and ci is None:
        ci = 1  # one score column = the positive class
    label = prep.classes[ci] if (prep.classes is not None and ci is not None) else None
    imp = np.abs(vals).mean(axis=0)
    total = float(imp.sum()) or 1.0
    order = np.argsort(-imp)
    rows = [
        FeatureImportance(
            feature=names[i],
            mean_abs_shap=float(imp[i]),
            share=float(imp[i] / total),
            direction=_direction(Xt[:, i], vals[:, i]),
        )
        for i in order[:30]
    ]
    oid = ctx.current_output_id or ""
    ctx.cache[f"shap:{oid}"] = ShapResult(vals, Xt, names, label, base, seed)
    top3 = float(imp[order[:3]].sum() / total)
    return ShapGlobalOutput(
        summary=f"Top features by mean |SHAP| on {len(idx)} train rows: "
        + ", ".join(f"{r.feature} ({r.share:.0%})" for r in rows[:3])
        + f"; the top 3 carry {top3:.0%} of the total."
        + (f" Explaining class '{label}'." if label else ""),
        ref=oid,
        cv_ref=res.ref,
        family=res.family,
        n_rows=int(len(idx)),
        n_features=len(names),
        explainer=explainer,
        class_label=label,
        base_value=finite(base),
        top_feature=rows[0].feature,
        top3_share=top3,
        features=rows,
        seconds=round(time.perf_counter() - t0, 2),
    )


# ---- shap_local ---------------------------------------------------------------------------------------
class ShapLocalInput(ToolInput):
    cv_ref: str
    k: int = Field(5, ge=1, le=20)
    class_index: int | None = Field(None, ge=0)
    seed: int | None = None


class Contribution(Row):
    feature: str
    shap: float


class LocalExplanation(Row):
    """Classification rows carry decoded class NAMES and probabilities (never encoded labels); regression
    rows carry predicted / actual values."""

    row_index: int  # position in the train split (an identifier, not data)
    fold: int
    explained_class: str | None = None  # the class the SHAP values are about
    explained_class_probability: float | None = None  # out-of-fold P(explained class)
    predicted_class: str | None = None  # argmax of the out-of-fold probabilities, as a class name
    predicted_probability: float | None = None  # out-of-fold P(predicted class)
    actual_class: str | None = None  # the true class name
    predicted_value: float | None = None  # regression: out-of-fold prediction
    actual_value: float | None = None  # regression: the true target
    base_value: float | None
    top_contributions: list[Contribution]  # largest |SHAP| first
    other_sum: float  # sum of all remaining features' SHAP


class ShapLocalOutput(ToolOutput):
    cv_ref: str
    family: str
    explainer: str
    class_label: str | None
    explanations: list[LocalExplanation]


def _describe_local(e: LocalExplanation) -> str:
    top = e.top_contributions[0]
    if e.predicted_class is not None:
        return (
            f"row {e.row_index}: predicted '{e.predicted_class}' (p={e.predicted_probability:.2f}), "
            f"actual '{e.actual_class}'; top driver {top.feature} ({top.shap:+.3g})"
        )
    return (
        f"row {e.row_index}: predicted {e.predicted_value:.4g}, actual {e.actual_value:.4g}; "
        f"top driver {top.feature} ({top.shap:+.3g})"
    )


@tool()
def shap_local(ctx: ToolContext, inp: ShapLocalInput) -> ShapLocalOutput:
    """Feature contributions for ``k`` seeded train rows, each from the CV fold model that held the row out.

    Returns names and SHAP values (top 8 per row plus the sum of the rest) and, for classification, the
    predicted class name with its probability and the actual class name. No raw rows or feature values.
    """
    res = get_cv(ctx, inp.cv_ref)
    explainer = _explainable(res.family)
    prep = prepare(ctx, res.metric)
    seed = ctx.seed if inp.seed is None else inp.seed
    covered = np.flatnonzero(res.covered)
    pick = np.sort(np.random.default_rng(seed).choice(covered, size=min(inp.k, covered.size), replace=False))
    pipe, est, rs = build_parts(prep, res.family, res.params, res.spec)
    X_in = prep.X[rs.input_columns]
    out: list[LocalExplanation] = []
    label = None
    for f, (tr, te) in enumerate(res.plan.splits):  # the folds that produced res.oof, not a fresh plan
        rows = np.intersect1d(pick, te)
        if rows.size == 0:
            continue
        p, m, Xt_tr, Xt = fit_fold(prep, clone(pipe), est, X_in, tr, rows)
        bg = np.asarray(Xt_tr, dtype=float) if explainer == "linear" else None
        vals, base, ci = _explain(m, np.asarray(Xt, dtype=float), inp.class_index, res.family, bg)
        names = feature_names(p)
        if prep.task_type == "binary":
            ci = 1 if ci is None else ci
        if prep.classes is not None and ci is not None:
            label = prep.classes[ci]
        for j, r in enumerate(rows):
            v = vals[j]
            order = np.argsort(-np.abs(v))
            top = order[:8]
            fields: dict = {}
            if prep.classes is not None:
                proba = res.oof[r]  # out-of-fold class probabilities, columns follow prep.classes
                pc = int(np.argmax(proba))
                fields = dict(
                    explained_class=prep.classes[ci] if ci is not None else None,
                    explained_class_probability=finite(proba[ci]) if ci is not None else None,
                    predicted_class=prep.classes[pc],
                    predicted_probability=finite(proba[pc]),
                    actual_class=prep.classes[int(prep.y[r])],
                )
            else:
                fields = dict(predicted_value=finite(res.oof[r]), actual_value=finite(prep.y[r]))
            out.append(
                LocalExplanation(
                    row_index=int(r),
                    fold=f,
                    base_value=finite(base),
                    top_contributions=[Contribution(feature=names[i], shap=float(v[i])) for i in top],
                    other_sum=float(v[order[8:]].sum()),
                    **fields,
                )
            )
    out.sort(key=lambda e: e.row_index)
    return ShapLocalOutput(
        summary=f"Out-of-fold {explainer} SHAP contributions for {len(out)} train row(s): "
        + "; ".join(_describe_local(e) for e in out[:3])
        + ".",
        cv_ref=res.ref,
        family=res.family,
        explainer=explainer,
        class_label=label,
        explanations=out,
    )


# ---- permutation_importance --------------------------------------------------------------------------
class PermutationImportanceInput(ToolInput):
    cv_ref: str = Field(description="Ref of the chosen train_cv / optuna_search result.")
    n_repeats: int = Field(3, ge=1, le=20)
    max_rows: int | None = Field(
        None, ge=50, description="Held-out rows scored over all folds; ceiling: limits.explain.shap_max_rows."
    )
    seed: int | None = None


class PermutationRow(Row):
    feature: str  # an input column (not a transformed model feature)
    importance: float  # mean drop of the primary metric when the column is shuffled (positive = it helps)
    importance_std: float  # over folds and repeats
    share: float  # of the total positive importance


class PermutationImportanceOutput(ToolOutput):
    cv_ref: str
    family: str
    metric: str
    n_rows: int
    n_features: int
    n_repeats: int
    top_feature: str
    top3_share: float
    features: list[PermutationRow]  # most important first, top 30
    seconds: float


@tool()
def permutation_importance(ctx: ToolContext, inp: PermutationImportanceInput) -> PermutationImportanceOutput:
    """Importance of each input column: how much the chosen model's CV score drops when the column is
    shuffled in the rows a fold model did not train on. Works for any model family; used when SHAP cannot run.

    TRAIN split only, out-of-fold, seeded. It says what the model relies on, not what causes the outcome.
    """
    t0 = time.perf_counter()
    res = get_cv(ctx, inp.cv_ref)
    prep = prepare(ctx, res.metric)
    seed = ctx.seed if inp.seed is None else inp.seed
    rng = np.random.default_rng(seed)
    cap = ctx.limits.explain.shap_max_rows
    per_fold = max(25, min(inp.max_rows or cap, cap) // max(1, len(res.plan.splits)))
    pipe, est, rs = build_parts(prep, res.family, res.params, res.spec)
    X_in = prep.X[rs.input_columns]
    columns = list(rs.input_columns)
    drops: dict[str, list[float]] = {c: [] for c in columns}
    sign = 1.0 if res.higher_is_better else -1.0
    n_rows = 0
    for f, (tr, te) in enumerate(res.plan.splits):
        if prep.n_classes and len(np.unique(prep.y[tr])) < prep.n_classes:
            continue
        te = te[sample_rows(len(te), per_fold, seed + f)]
        p, m, _, Xt = fit_fold(prep, clone(pipe), est, X_in, tr, te)
        rows = X_in.iloc[te]

        def score(Z: np.ndarray, y: np.ndarray = prep.y[te], model=m) -> float:
            label, pv = predict_parts(model, Z, prep.task_type, res.family)
            return score_parts(prep.task_type, [res.metric], y, label, pv, prep.n_classes)[res.metric]

        base = score(np.asarray(Xt, dtype=float))
        if not np.isfinite(base):
            continue
        n_rows += len(te)
        for col in columns:
            for _ in range(inp.n_repeats):
                shuffled = rows.copy()
                shuffled[col] = rows[col].iloc[rng.permutation(len(rows))].set_axis(rows.index)
                s = score(np.asarray(p.transform(shuffled), dtype=float))
                if np.isfinite(s):
                    drops[col].append(sign * (base - s))
    if n_rows == 0:
        raise ValueError("No fold could be scored, so permutation importance cannot be computed.")
    mean = {c: float(np.mean(v)) if v else 0.0 for c, v in drops.items()}
    total = sum(max(v, 0.0) for v in mean.values()) or 1.0
    order = sorted(columns, key=lambda c: -mean[c])
    rows_out = [
        PermutationRow(
            feature=c,
            importance=mean[c],
            importance_std=float(np.std(drops[c], ddof=1)) if len(drops[c]) > 1 else 0.0,
            share=max(mean[c], 0.0) / total,
        )
        for c in order
    ]
    top3 = float(sum(r.share for r in rows_out[:3]))
    return PermutationImportanceOutput(
        summary=f"Permutation importance on {n_rows} out-of-fold train rows ({res.metric}): "
        + ", ".join(f"{r.feature} ({r.share:.0%})" for r in rows_out[:3])
        + f"; the top 3 carry {top3:.0%} of the total.",
        cv_ref=res.ref,
        family=res.family,
        metric=res.metric,
        n_rows=n_rows,
        n_features=len(columns),
        n_repeats=inp.n_repeats,
        top_feature=rows_out[0].feature,
        top3_share=top3,
        features=rows_out[:30],
        seconds=round(time.perf_counter() - t0, 2),
    )

