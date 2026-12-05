"""Classification decision tools: threshold analysis and calibration, both from OUT-OF-FOLD predictions.

- ``threshold_analysis`` (binary): precision, recall and F1 at every threshold from 0.01 to 0.99, and, when the
  goal (or the caller) names a recall or precision target, the threshold that meets it with the best other
  metric. The dashboard's threshold slider only LOOKS UP this precomputed table; it never computes anything.
- ``calibration_check`` (binary and multiclass): Brier score, expected calibration error and a reliability
  curve. A well-calibrated model's "70%" really is right about 70% of the time.

Both read the in-memory CV result of a model trained earlier in the same session (``train_cv`` / ``baseline``),
so they only ever see train rows that were held out by a fold; never the test split. No LLM, no randomness.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import plotly.graph_objects as go
from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.goals import parse_goal_targets
from dsagent.core.outputs import ToolInput, ToolOutput, finite, tool
from dsagent.tools.charts import ACCENT, NEUTRALS, PALETTE, PRIMARY, _layout, fig_json
from dsagent.tools.common import Row
from dsagent.tools.modeling import get_cv

THRESHOLDS = np.round(np.linspace(0.01, 0.99, 99), 2)
ECE_WELL, ECE_MODERATE = 0.03, 0.08  # expected-calibration-error bands for the verdict


# ---- parsing a target out of the goal text (core.goals does the work) ---------------------------------------
def parse_metric_target(text: str | None) -> tuple[Literal["recall", "precision", "f1"], float] | None:
    """The first recall / precision / F1 target named in free text, e.g. "catch 80% recall", "precision of at
    least 0.9". Returns ``(kind, value in (0, 1])`` or ``None``. Pure string handling (``core.goals``)."""
    targets = parse_goal_targets(text)
    return (targets[0].metric, targets[0].min_value) if targets else None


# ---- threshold_analysis ---------------------------------------------------------------------------------
class ThresholdPoint(Row):
    threshold: float
    precision: float | None  # None when nothing is flagged at this threshold
    recall: float | None
    f1: float | None
    n_flagged: int
    share_flagged: float


class ThresholdAnalysisInput(ToolInput):
    cv_ref: str = Field(description="Ref of the chosen binary classifier's train_cv / baseline result.")
    goal_text: str | None = Field(
        None, description="The user's goal; a recall/precision target in it is used."
    )
    target_recall: float | None = Field(None, gt=0, le=1, description="Overrides the goal text.")
    target_precision: float | None = Field(None, gt=0, le=1, description="Overrides the goal text.")
    target_f1: float | None = Field(None, gt=0, le=1, description="Overrides the goal text.")
    at_threshold: float | None = Field(None, ge=0, le=1, description="Also report this decision threshold.")


class ThresholdAnalysisOutput(ToolOutput):
    cv_ref: str
    family: str
    positive_class: str
    n_rows: int
    positive_rate: float
    points: list[ThresholdPoint]
    target_kind: str | None
    target_value: float | None
    target_source: str | None  # "input" | "goal" | None
    target_met: bool | None
    default_point: ThresholdPoint  # at threshold 0.5
    best_f1: ThresholdPoint
    recommended: ThresholdPoint
    recommended_reason: str
    chosen_point: ThresholdPoint | None = None  # the scores at ``at_threshold`` (the nearest evaluated one)
    title: str
    figure: dict


def _at(y: np.ndarray, p: np.ndarray) -> list[ThresholdPoint]:
    """Precision / recall / F1 at every threshold, all vectorized (flag = probability >= threshold)."""
    flag = p[:, None] >= THRESHOLDS[None, :]
    pos = y[:, None] == 1
    tp = (flag & pos).sum(axis=0).astype(float)
    n_flag = flag.sum(axis=0).astype(float)
    n_pos = float(y.sum())
    n = float(len(y))
    out = []
    for i, t in enumerate(THRESHOLDS):
        prec = tp[i] / n_flag[i] if n_flag[i] > 0 else None
        rec = tp[i] / n_pos if n_pos > 0 else None
        f1 = (2 * tp[i] / (n_flag[i] + n_pos)) if (n_flag[i] + n_pos) > 0 else None
        out.append(
            ThresholdPoint(
                threshold=float(t),
                precision=finite(prec),
                recall=finite(rec),
                f1=finite(f1),
                n_flagged=int(n_flag[i]),
                share_flagged=float(n_flag[i] / n),
            )
        )
    return out


def _recommend(
    points: list[ThresholdPoint], kind: str | None, value: float | None
) -> tuple[ThresholdPoint, str, bool | None]:
    """The recommended point, a plain reason, and whether a stated target was met."""
    scored = [p for p in points if p.f1 is not None]
    best_f1 = max(scored, key=lambda p: (p.f1, p.threshold)) if scored else points[len(points) // 2]
    if kind is None or value is None:
        return (
            best_f1,
            "No recall or precision target was given, so the threshold with the best F1 is suggested.",
            None,
        )
    if kind == "f1":
        met = best_f1.f1 is not None and best_f1.f1 >= value
        return (
            best_f1,
            (
                f"The threshold with the best F1 {'reaches' if met else 'still misses'} the F1 target of "
                f"{value:.2f}."
            ),
            bool(met),
        )
    if kind == "recall":
        ok = [p for p in points if p.recall is not None and p.recall >= value and p.precision is not None]
        if ok:
            pick = max(ok, key=lambda p: (p.precision, p.threshold))
            return (
                pick,
                (
                    f"Highest threshold that still reaches the recall target of {value:.0%}; "
                    "it gives the best precision among thresholds that do."
                ),
                True,
            )
        have = [p for p in points if p.recall is not None]
        pick = max(have, key=lambda p: (p.recall, -p.threshold)) if have else best_f1
        return pick, f"No threshold reaches a recall of {value:.0%}; this one gets the closest.", False
    ok = [p for p in points if p.precision is not None and p.precision >= value and p.recall is not None]
    if ok:
        pick = max(ok, key=lambda p: (p.recall, -p.threshold))
        return (
            pick,
            (
                f"Lowest threshold that still reaches the precision target of {value:.0%}; "
                "it gives the best recall among thresholds that do."
            ),
            True,
        )
    have = [p for p in points if p.precision is not None and (p.recall or 0) > 0]
    pick = max(have, key=lambda p: (p.precision, p.threshold)) if have else best_f1
    return pick, f"No threshold reaches a precision of {value:.0%}; this one gets the closest.", False


@tool()
def threshold_analysis(ctx: ToolContext, inp: ThresholdAnalysisInput) -> ThresholdAnalysisOutput:
    """Precision, recall and F1 across thresholds on OUT-OF-FOLD probabilities (binary targets only).

    If the goal text (or ``target_recall`` / ``target_precision``) names a recall or precision target, the
    recommended threshold is the one that meets it with the best other metric (best precision for a recall
    target, best recall for a precision target); otherwise the best-F1 threshold. The full table is returned so
    a UI can show any threshold without computing anything.
    """
    r = get_cv(ctx, inp.cv_ref)
    if r.task_type != "binary" or r.classes is None:
        raise ValueError("threshold_analysis is for binary classification targets.")
    cov = r.covered
    y, p = r.y[cov].astype(int), r.oof[cov][:, 1]
    points = _at(y, p)
    kind = value = source = None
    if inp.target_recall is not None:
        kind, value, source = "recall", float(inp.target_recall), "input"
    elif inp.target_precision is not None:
        kind, value, source = "precision", float(inp.target_precision), "input"
    elif inp.target_f1 is not None:
        kind, value, source = "f1", float(inp.target_f1), "input"
    elif (parsed := parse_metric_target(inp.goal_text)) is not None:
        (kind, value), source = parsed, "goal"
    rec, why, met = _recommend(points, kind, value)
    chosen = (
        None if inp.at_threshold is None else min(points, key=lambda pt: abs(pt.threshold - inp.at_threshold))
    )
    default = next(pt for pt in points if abs(pt.threshold - 0.5) < 1e-9)
    scored = [pt for pt in points if pt.f1 is not None]
    best = max(scored, key=lambda pt: (pt.f1, pt.threshold)) if scored else default

    xs = [pt.threshold for pt in points]
    fig = go.Figure()
    for name, key, color in (
        ("precision", "precision", PRIMARY),
        ("recall", "recall", ACCENT),
        ("F1", "f1", PALETTE["green"]),
    ):
        fig.add_trace(
            go.Scatter(x=xs, y=[getattr(pt, key) for pt in points], mode="lines", name=name,
                       line={"color": color, "width": 2}, connectgaps=False)
        )  # fmt: skip
    fig.add_vline(x=rec.threshold, line={"color": NEUTRALS["text"], "dash": "dash"})
    title = f"Precision, recall and F1 by threshold ({r.family}, out-of-fold)"
    _layout(fig, title, "threshold", "score")
    fig.update_yaxes(range=[0, 1.02])
    pos = r.classes[1]
    pr = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    return ThresholdAnalysisOutput(
        summary=(
            f"At the suggested threshold {rec.threshold:.2f}: precision {pr(rec.precision)}, recall "
            f"{pr(rec.recall)}, F1 {pr(rec.f1)} on {int(cov.sum())} out-of-fold rows"
            + (f" (target {kind} {value:.0%}: {'met' if met else 'not met'})." if kind else ".")
        ),
        cv_ref=r.ref,
        family=r.family,
        positive_class=pos,
        n_rows=int(cov.sum()),
        positive_rate=float(y.mean()),
        points=points,
        target_kind=kind,
        target_value=value,
        target_source=source,
        target_met=met,
        default_point=default,
        best_f1=best,
        recommended=rec,
        recommended_reason=why,
        chosen_point=chosen,
        title=title,
        figure=fig_json(fig),
    )


# ---- calibration_check ----------------------------------------------------------------------------------
class CalibrationBin(Row):
    lo: float
    hi: float
    mean_predicted: float
    observed_rate: float
    count: int


class CalibrationCheckInput(ToolInput):
    cv_ref: str = Field(description="Ref of the chosen classifier's train_cv / baseline result.")
    n_bins: int = Field(10, ge=3, le=20)


class CalibrationCheckOutput(ToolOutput):
    cv_ref: str
    family: str
    task_type: str
    positive_class: str | None  # binary: the class the probabilities are about
    n_rows: int
    brier: float | None
    brier_reference: float | None  # Brier of always predicting the class shares ("no skill")
    brier_skill: float | None  # 1 - brier / reference; 0 = no better than the shares, 1 = perfect
    ece: float | None  # expected calibration error: average |observed - predicted| over bins
    max_gap: float | None
    verdict: str  # well_calibrated | moderately_calibrated | poorly_calibrated
    bins: list[CalibrationBin]
    title: str
    figure: dict


@tool()
def calibration_check(ctx: ToolContext, inp: CalibrationCheckInput) -> CalibrationCheckOutput:
    """Brier score and a reliability curve from OUT-OF-FOLD probabilities (classification only).

    Binary: probabilities of the positive class. Multiclass: the Brier score sums over classes and the
    reliability curve compares the model's top-class confidence with how often that class was right.
    """
    r = get_cv(ctx, inp.cv_ref)
    if r.classes is None or r.task_type not in ("binary", "multiclass"):
        raise ValueError("calibration_check is for classification targets.")
    cov = r.covered
    y, P = r.y[cov].astype(int), r.oof[cov]
    k = P.shape[1]
    onehot = np.eye(k)[y]
    brier = float(((P - onehot) ** 2).sum(axis=1).mean())
    if r.task_type == "binary":
        brier = float(((P[:, 1] - y) ** 2).mean())
        prev = float(y.mean())
        ref = prev * (1 - prev)
        conf, hit, label = P[:, 1], y.astype(float), r.classes[1]
        x_title = "predicted probability of " + str(label)
    else:
        shares = onehot.mean(axis=0)
        ref = float(1 - (shares**2).sum())
        conf, hit, label = P.max(axis=1), (P.argmax(axis=1) == y).astype(float), None
        x_title = "predicted confidence (top class)"
    edges = np.linspace(0.0, 1.0, inp.n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, inp.n_bins - 1)
    bins: list[CalibrationBin] = []
    for b in range(inp.n_bins):
        m = idx == b
        if m.any():
            bins.append(
                CalibrationBin(
                    lo=float(edges[b]), hi=float(edges[b + 1]), mean_predicted=float(conf[m].mean()),
                    observed_rate=float(hit[m].mean()), count=int(m.sum()),
                )
            )  # fmt: skip
    n = int(len(y))
    gaps = [abs(b.observed_rate - b.mean_predicted) for b in bins]
    ece = float(sum(b.count / n * g for b, g in zip(bins, gaps, strict=True))) if bins else None
    max_gap = float(max(gaps)) if gaps else None
    skill = (1 - brier / ref) if ref > 0 else None
    verdict = (
        "poorly_calibrated" if ece is None or ece > ECE_MODERATE
        else "moderately_calibrated" if ece > ECE_WELL else "well_calibrated"
    )  # fmt: skip

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfectly calibrated",
                             line={"color": NEUTRALS["grid"], "dash": "dash"}))  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=[b.mean_predicted for b in bins], y=[b.observed_rate for b in bins], mode="lines+markers",
            name=f"{r.family}", line={"color": PRIMARY, "width": 2}, marker={"size": 7},
            customdata=[b.count for b in bins], hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}<br>n=%{customdata}<extra></extra>",
        )
    )  # fmt: skip
    title = f"Reliability curve ({r.family}, out-of-fold)"
    _layout(fig, title, x_title, "observed share")
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.02])
    return CalibrationCheckOutput(
        summary=(
            f"Brier score {brier:.4f} (no-skill reference {ref:.4f}); expected calibration error "
            f"{ece:.4f}: {verdict.replace('_', ' ')}."
            if ece is not None
            else f"Brier score {brier:.4f}."
        ),
        cv_ref=r.ref,
        family=r.family,
        task_type=r.task_type,
        positive_class=label,
        n_rows=n,
        brier=finite(brier),
        brier_reference=finite(ref),
        brier_skill=finite(skill),
        ece=finite(ece),
        max_gap=finite(max_gap),
        verdict=verdict,
        bins=bins,
        title=title,
        figure=fig_json(fig),
    )
