"""Chart tools: each returns a Plotly figure as JSON (a dict) inside a ToolOutput. No LLM, no files.

One colorblind-safe palette (Okabe & Ito, 2008) is defined here and used by every chart.
"""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import polars as pl
from pydantic import Field
from scipy.stats import rankdata, spearmanr
from sklearn import metrics as skm

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, tool
from dsagent.tools.common import encode_column, sample_rows
from dsagent.tools.explain import ShapResult
from dsagent.tools.modeling import CVResult, get_cv, ranked_results

# ---- the ONE palette (Okabe-Ito) ----------------------------------------------------------------------
PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "sky": "#56B4E9",
    "vermillion": "#D55E00",
    "yellow": "#F0E442",
    "black": "#000000",
}
CATEGORICAL = [
    PALETTE[k] for k in ("blue", "orange", "green", "pink", "sky", "vermillion", "yellow", "black")
]
PRIMARY = PALETTE["blue"]
ACCENT = PALETTE["vermillion"]
# Diverging (blue - white - vermillion) for correlations; light grey -> vermillion for missingness.
NEUTRALS: dict[str, str] = {"white": "#FFFFFF", "grid": "#E5E5E5", "absent": "#EEEEEE", "text": "#333333"}
DIVERGING = [[0.0, PALETTE["blue"]], [0.5, NEUTRALS["white"]], [1.0, PALETTE["vermillion"]]]
MISSINGNESS = [[0.0, NEUTRALS["absent"]], [1.0, PALETTE["vermillion"]]]


def _layout(fig: go.Figure, title: str, xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    # template="none": Plotly's built-in templates embed a full off-palette theme in every figure's JSON.
    fig.update_layout(
        title={"text": title, "x": 0.01},
        template="none",
        colorway=CATEGORICAL,
        paper_bgcolor=NEUTRALS["white"],
        plot_bgcolor=NEUTRALS["white"],
        font={"family": "system-ui, Segoe UI, sans-serif", "size": 13, "color": NEUTRALS["text"]},
        margin={"l": 60, "r": 20, "t": 50, "b": 55},
        xaxis_title=xtitle,
        yaxis_title=ytitle,
        height=380,
    )
    fig.update_xaxes(gridcolor=NEUTRALS["grid"], zerolinecolor=NEUTRALS["grid"], automargin=True)
    fig.update_yaxes(gridcolor=NEUTRALS["grid"], zerolinecolor=NEUTRALS["grid"], automargin=True)
    return fig


def fig_json(fig: go.Figure) -> dict:
    """Plain-JSON dict of a figure (lists, not binary arrays), ready for ``Plotly.newPlot``."""
    return json.loads(fig.to_json())


class ChartOutput(ToolOutput):
    title: str
    figure: dict


# ---- histogram ----------------------------------------------------------------------------------------
class HistogramInput(ToolInput):
    column: str
    bins: int = Field(30, ge=2, le=200)


@tool()
def histogram(ctx: ToolContext, inp: HistogramInput) -> ChartOutput:
    """Histogram of a numeric column."""
    if inp.column not in ctx.df.columns:
        raise ValueError(f"Unknown column {inp.column!r}")
    x = ctx.df[inp.column].drop_nulls().cast(pl.Float64).to_numpy()
    if x.size == 0:
        raise ValueError(f"Column {inp.column!r} has no values")
    counts, edges = np.histogram(x, bins=inp.bins)
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()
    fig = go.Figure(go.Bar(x=centers, y=counts.tolist(), marker_color=PRIMARY, name=inp.column))
    title = f"Distribution of {inp.column}"
    _layout(fig, title, inp.column, "count")
    return ChartOutput(
        summary=f"Histogram of '{inp.column}' ({x.size} values, {inp.bins} bins).",
        title=title,
        figure=fig_json(fig),
    )


# ---- bar_top_k ----------------------------------------------------------------------------------------
class BarTopKInput(ToolInput):
    column: str
    k: int = Field(10, ge=1, le=50)


@tool()
def bar_top_k(ctx: ToolContext, inp: BarTopKInput) -> ChartOutput:
    """Bar chart of the ``k`` most frequent values of a column."""
    if inp.column not in ctx.df.columns:
        raise ValueError(f"Unknown column {inp.column!r}")
    s = ctx.df[inp.column].drop_nulls()
    vc = s.cast(pl.String).value_counts(sort=True).head(inp.k)
    labels = [str(v) for v in vc[vc.columns[0]].to_list()][::-1]
    counts = [int(c) for c in vc[vc.columns[1]].to_list()][::-1]
    fig = go.Figure(go.Bar(x=counts, y=labels, orientation="h", marker_color=PRIMARY))
    title = f"Top {len(labels)} values of {inp.column}"
    _layout(fig, title, "count", inp.column)
    fig.update_yaxes(type="category")
    return ChartOutput(
        summary=f"Top-{len(labels)} values of '{inp.column}' ({s.n_unique()} distinct).",
        title=title,
        figure=fig_json(fig),
    )


# ---- missingness_matrix -------------------------------------------------------------------------------
class MissingnessInput(ToolInput):
    max_row_bins: int = Field(120, ge=10, le=400)
    max_columns: int = Field(60, ge=1, le=200)


@tool()
def missingness_matrix(ctx: ToolContext, inp: MissingnessInput) -> ChartOutput:
    """Heatmap of the share of missing values per column across consecutive blocks of rows."""
    df = ctx.df
    cols = [c for c in df.columns if df[c].null_count() > 0][: inp.max_columns]
    n = df.height
    if not cols:
        fig = go.Figure()
        fig.add_annotation(text="No missing values", showarrow=False, font={"size": 16})
        title = "Missingness by row block"
        _layout(fig, title)
        return ChartOutput(summary="No column has missing values.", title=title, figure=fig_json(fig))
    bins = min(inp.max_row_bins, n)
    edges = np.linspace(0, n, bins + 1).astype(int)
    z = np.zeros((len(cols), bins))
    for i, c in enumerate(cols):
        m = df[c].is_null().to_numpy()
        for b in range(bins):
            seg = m[edges[b] : edges[b + 1]]
            z[i, b] = seg.mean() if seg.size else 0.0
    fig = go.Figure(
        go.Heatmap(
            z=z.round(4).tolist(),
            x=[int(e) for e in edges[:-1]],
            y=cols,
            zmin=0,
            zmax=1,
            colorscale=MISSINGNESS,
            colorbar={"title": "share missing"},
        )
    )
    title = "Missingness by row block"
    _layout(fig, title, "row index (blocks)", None)
    fig.update_layout(height=max(300, 40 * len(cols) + 120))
    worst = max(cols, key=lambda c: df[c].null_count())
    return ChartOutput(
        summary=f"Missingness matrix for {len(cols)} column(s) with gaps; most missing: '{worst}'.",
        title=title,
        figure=fig_json(fig),
    )


# ---- correlation_heatmap ------------------------------------------------------------------------------
class CorrelationInput(ToolInput):
    method: str = Field("spearman", pattern="^(pearson|spearman)$")
    max_columns: int = Field(25, ge=2, le=60)
    max_rows: int = Field(50_000, ge=1000)


@tool()
def correlation_heatmap(ctx: ToolContext, inp: CorrelationInput) -> ChartOutput:
    """Correlation matrix of numeric columns (Spearman by default), as a diverging heatmap."""
    cols = ctx.columns_of("numeric", "boolean", exclude_target=False)[: inp.max_columns]
    if len(cols) < 2:
        raise ValueError("Need at least two numeric columns for a correlation heatmap")
    idx = sample_rows(ctx.df.height, inp.max_rows, ctx.seed)
    X = np.column_stack([encode_column(ctx.df[c], "numeric")[idx] for c in cols])
    if inp.method == "spearman":
        z = np.asarray(spearmanr(X, nan_policy="omit").statistic, dtype=float)
    else:  # pairwise-complete Pearson
        z = np.asarray(np.ma.corrcoef(np.ma.masked_invalid(X), rowvar=False, allow_masked=True).filled(0.0))
    z = np.nan_to_num(z, nan=0.0)
    fig = go.Figure(
        go.Heatmap(
            z=z.round(3).tolist(),
            x=cols,
            y=cols,
            zmin=-1,
            zmax=1,
            colorscale=DIVERGING,
            colorbar={"title": inp.method},
        )
    )
    title = f"{inp.method.title()} correlation"
    _layout(fig, title)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(380, 28 * len(cols) + 140))
    off = np.abs(z - np.eye(len(cols)))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    return ChartOutput(
        summary=(
            f"{inp.method} correlation of {len(cols)} columns; "
            f"strongest pair: {cols[i]} / {cols[j]} ({z[i, j]:.2f})."
        ),
        title=title,
        figure=fig_json(fig),
    )


# ---- target_distribution_chart ------------------------------------------------------------------------
class TargetChartInput(ToolInput):
    target: str | None = None
    bins: int = Field(30, ge=2, le=200)


@tool()
def target_distribution_chart(ctx: ToolContext, inp: TargetChartInput) -> ChartOutput:
    """Class-count bars for classification targets; histogram for regression targets."""
    target = ctx.resolve_target(inp.target)
    s = ctx.df[target].drop_nulls()
    if ctx.task_type in ("binary", "multiclass"):
        vc = s.cast(pl.String).value_counts(sort=True)
        labels = [str(v) for v in vc[vc.columns[0]].to_list()]
        counts = [int(c) for c in vc[vc.columns[1]].to_list()]
        colors = [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(labels))]
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=counts,
                marker_color=colors,
                text=[f"{c / s.len():.1%}" for c in counts],
                textposition="outside",
            )
        )
        fig.update_xaxes(type="category")
        title = f"Target classes: {target}"
        _layout(fig, title, target, "count")
        summary = (
            f"Class counts of '{target}': "
            + ", ".join(f"{lab}={c}" for lab, c in zip(labels, counts, strict=True))
            + "."
        )
    else:
        x = s.cast(pl.Float64).to_numpy()
        counts, edges = np.histogram(x, bins=inp.bins)
        fig = go.Figure(
            go.Bar(x=((edges[:-1] + edges[1:]) / 2).tolist(), y=counts.tolist(), marker_color=PRIMARY)
        )
        title = f"Target distribution: {target}"
        _layout(fig, title, target, "count")
        summary = f"Histogram of target '{target}' ({x.size} values)."
    return ChartOutput(summary=summary, title=title, figure=fig_json(fig))


# =======================================================================================================
# Model charts (Phase 1B). They read in-memory CV / SHAP results produced earlier in the same session by
# train_cv / baseline / shap_global (referenced by output id). Out-of-fold predictions only; never test data.
# =======================================================================================================
def _cv(ctx: ToolContext, ref: str) -> CVResult:
    return get_cv(ctx, ref)


# ---- leaderboard_bar ----------------------------------------------------------------------------------
class LeaderboardBarInput(ToolInput):
    refs: list[str] | None = None


@tool()
def leaderboard_bar(ctx: ToolContext, inp: LeaderboardBarInput) -> ChartOutput:
    """Horizontal bars of mean CV score with +/- one std error bars, best model on top."""
    ranked = ranked_results(ctx, inp.refs)
    best = ranked[0]
    labels = [f"{r.family} ({r.ref.split('-')[-1]})" for r in ranked][::-1]
    means = [r.mean for r in ranked][::-1]
    stds = [r.std for r in ranked][::-1]
    colors = [ACCENT if r is best else NEUTRALS["grid"] if r.family == "dummy" else PRIMARY for r in ranked][
        ::-1
    ]
    fig = go.Figure(
        go.Bar(
            x=means,
            y=labels,
            orientation="h",
            marker_color=colors,
            error_x={"type": "data", "array": stds, "color": NEUTRALS["text"]},
            text=[f"{m:.4f}" for m in means],
            textposition="inside",
        )
    )
    fig.update_yaxes(type="category")
    arrow = "higher is better" if best.higher_is_better else "lower is better"
    title = f"Model comparison: {best.metric} (mean +/- std over folds)"
    _layout(fig, title, f"{best.metric} ({arrow})", None)
    fig.update_layout(height=max(280, 60 * len(ranked) + 120))
    return ChartOutput(
        summary=(
            f"Leaderboard chart of {len(ranked)} model(s); "
            f"best by {best.metric}: {best.family} ({best.mean:.4f})."
        ),
        title=title,
        figure=fig_json(fig),
    )


# ---- confusion_matrix_cv ------------------------------------------------------------------------------
class ConfusionInput(ToolInput):
    cv_ref: str
    normalize: bool = Field(True, description="Rows sum to 1 (share of each true class), else raw counts.")


@tool()
def confusion_matrix_cv(ctx: ToolContext, inp: ConfusionInput) -> ChartOutput:
    """Confusion matrix from OUT-OF-FOLD predictions (every row predicted by a model that never trained on
    it)."""
    r = _cv(ctx, inp.cv_ref)
    if r.classes is None:
        raise ValueError("confusion_matrix_cv is for classification targets.")
    cov = r.covered
    y, pred = r.y[cov], r.oof[cov].argmax(axis=1)
    k = len(r.classes)
    cm = skm.confusion_matrix(y, pred, labels=list(range(k)))
    z = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if inp.normalize else cm
    # count on the first line, the share of the true class on its own line below
    text = [
        [f"<b>{cm[i, j]:,}</b>" + (f"<br>{z[i, j]:.0%} of true" if inp.normalize else "") for j in range(k)]
        for i in range(k)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=np.round(z, 4).tolist(),
            x=r.classes,
            y=r.classes,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, NEUTRALS["white"]], [1.0, PRIMARY]],
            zmin=0,
            showscale=False,
        )
    )
    fig.update_xaxes(type="category", title="predicted")
    fig.update_yaxes(type="category", title="true", autorange="reversed")
    title = f"Out-of-fold confusion matrix ({r.family})"
    _layout(fig, title, "predicted", "true")
    fig.update_yaxes(autorange="reversed")
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    worst = int(np.argmin(recall))
    return ChartOutput(
        summary=f"Out-of-fold accuracy {cm.trace() / cm.sum():.4f} on {int(cm.sum())} rows; weakest class: "
        f"'{r.classes[worst]}' (recall {recall[worst]:.2f}).",
        title=title,
        figure=fig_json(fig),
    )


# ---- roc_curve ----------------------------------------------------------------------------------------
class RocInput(ToolInput):
    cv_ref: str


@tool()
def roc_curve(ctx: ToolContext, inp: RocInput) -> ChartOutput:
    """ROC curve from pooled OUT-OF-FOLD probabilities (binary targets only)."""
    r = _cv(ctx, inp.cv_ref)
    if r.task_type != "binary":
        raise ValueError("roc_curve is for binary classification targets.")
    cov = r.covered
    y, p = r.y[cov], r.oof[cov][:, 1]
    fpr, tpr, _ = skm.roc_curve(y, p)
    auc = skm.roc_auc_score(y, p)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="chance", line={"color": NEUTRALS["grid"], "dash": "dash"}
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fpr.tolist(),
            y=tpr.tolist(),
            mode="lines",
            name=f"{r.family} (AUC {auc:.3f})",
            line={"color": PRIMARY, "width": 2},
        )
    )
    title = f"Out-of-fold ROC curve ({r.family})"
    _layout(fig, title, "false positive rate", "true positive rate")
    fig.update_layout(legend={"x": 0.55, "y": 0.1})
    return ChartOutput(
        summary=f"Pooled out-of-fold ROC AUC {auc:.4f} on {int(cov.sum())} rows "
        "(pooled over folds, so it can differ slightly from the mean of the per-fold AUCs).",
        title=title,
        figure=fig_json(fig),
    )


# ---- residuals_cv -------------------------------------------------------------------------------------
class ResidualsInput(ToolInput):
    cv_ref: str
    max_points: int = Field(2000, ge=100, le=10_000)


@tool()
def residuals_cv(ctx: ToolContext, inp: ResidualsInput) -> ChartOutput:
    """Residuals (actual - predicted) vs predicted from OUT-OF-FOLD predictions (regression only)."""
    r = _cv(ctx, inp.cv_ref)
    if r.task_type != "regression":
        raise ValueError("residuals_cv is for regression targets.")
    idx = np.flatnonzero(r.covered)
    resid_all = r.y[idx] - r.oof[idx]
    take = sample_rows(len(idx), inp.max_points, ctx.seed)
    fig = go.Figure(
        go.Scatter(
            x=r.oof[idx][take].tolist(),
            y=resid_all[take].tolist(),
            mode="markers",
            marker={"color": PRIMARY, "size": 5, "opacity": 0.45},
            name="residual",
        )
    )
    fig.add_hline(y=0, line={"color": ACCENT, "dash": "dash"})
    title = f"Out-of-fold residuals ({r.family})"
    _layout(fig, title, "predicted", "actual - predicted")
    return ChartOutput(
        summary=f"Out-of-fold residuals on {len(idx)} rows: mean {resid_all.mean():+.4g}, "
        f"std {resid_all.std():.4g}, "
        f"mean absolute {np.abs(resid_all).mean():.4g}. Plotted: {len(take)} seeded points.",
        title=title,
        figure=fig_json(fig),
    )


# ---- SHAP charts --------------------------------------------------------------------------------------
class ShapChartInput(ToolInput):
    ref: str = Field(description="The ref returned by shap_global.")
    top_n: int = Field(15, ge=3, le=40)
    max_points: int = Field(400, ge=50, le=2000)


def _shap(ctx: ToolContext, ref: str) -> ShapResult:
    s = ctx.cache.get(f"shap:{ref}")
    if s is None:
        raise KeyError(f"No SHAP result {ref!r} in memory; run shap_global again.")
    return s


@tool()
def shap_bar(ctx: ToolContext, inp: ShapChartInput) -> ChartOutput:
    """Bar chart of mean |SHAP| per feature (global importance)."""
    s = _shap(ctx, inp.ref)
    imp = np.abs(s.values).mean(axis=0)
    order = np.argsort(-imp)[: inp.top_n][::-1]
    fig = go.Figure(
        go.Bar(x=imp[order].tolist(), y=[s.names[i] for i in order], orientation="h", marker_color=PRIMARY)
    )
    fig.update_yaxes(type="category")
    title = "Global feature importance (mean |SHAP|)" + (
        f", class '{s.class_label}'" if s.class_label else ""
    )
    _layout(fig, title, "mean |SHAP value|", None)
    fig.update_layout(height=max(300, 26 * len(order) + 120))
    return ChartOutput(
        summary=f"SHAP importance bars for the top {len(order)} of {len(s.names)} features.",
        title=title,
        figure=fig_json(fig),
    )


@tool()
def shap_beeswarm(ctx: ToolContext, inp: ShapChartInput) -> ChartOutput:
    """Beeswarm: each dot is a row; x = its SHAP value, color = the feature's value (low to high)."""
    s = _shap(ctx, inp.ref)
    n_rows = s.values.shape[0]
    imp = np.abs(s.values).mean(axis=0)
    order = np.argsort(-imp)[: min(inp.top_n, 12)][::-1]
    take = sample_rows(n_rows, inp.max_points, s.seed)
    rng = np.random.default_rng(s.seed)
    fig = go.Figure()
    for pos, j in enumerate(order):
        col = s.features[take, j]
        rk = rankdata(col) / len(col) if np.ptp(col) > 0 else np.full(len(col), 0.5)
        fig.add_trace(
            go.Scatter(
                x=s.values[take, j].tolist(),
                y=(pos + rng.uniform(-0.28, 0.28, len(take))).tolist(),
                mode="markers",
                marker={
                    "size": 5,
                    "color": rk.tolist(),
                    "colorscale": DIVERGING,
                    "cmin": 0,
                    "cmax": 1,
                    "opacity": 0.75,
                    "showscale": pos == len(order) - 1,
                    "colorbar": {
                        "title": "feature value",
                        "tickvals": [0, 1],
                        "ticktext": ["low", "high"],
                        "len": 0.6,
                    },
                },
                showlegend=False,
                hoverinfo="x",
            )
        )
    title = "SHAP beeswarm" + (f", class '{s.class_label}'" if s.class_label else "")
    _layout(fig, title, "SHAP value (impact on the model's output)", None)
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(order))), ticktext=[s.names[j] for j in order])
    fig.add_vline(x=0, line={"color": NEUTRALS["grid"]})
    fig.update_layout(height=max(320, 40 * len(order) + 130))
    return ChartOutput(
        summary=f"SHAP beeswarm of {len(take)} rows for the top {len(order)} features.",
        title=title,
        figure=fig_json(fig),
    )
