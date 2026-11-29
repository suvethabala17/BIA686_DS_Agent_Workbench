"""threshold_analysis and calibration_check: out-of-fold decision tools (no LLM, no test split)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import brier_score_loss

from dsagent.core.context import ToolContext
from dsagent.tools import classification as K
from dsagent.tools import modeling as M


def train(ctx, family="lightgbm"):
    params = {"n_estimators": 20} if family != "linear" else {}
    return M.train_cv(ctx, M.TrainCVInput(family=family, params=params, folds=3))


def thr(ctx, ref, **kw):
    return K.threshold_analysis(ctx, K.ThresholdAnalysisInput(cv_ref=ref, **kw))


# ---- parsing a target out of the goal ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("predict churn and catch at least 80% recall", ("recall", 0.8)),
        ("I need recall of 0.9 on fraud", ("recall", 0.9)),
        ("we want 95 percent precision", ("precision", 0.95)),
        ("precision >= 70%", ("precision", 0.7)),
        ("90% of recall please", ("recall", 0.9)),
        ("sensitivity at least 85", ("recall", 0.85)),
        ("predict churn and tell me what drives it", None),
        ("", None),
        (None, None),
        ("recall of 250", None),  # not a share
    ],
)
def test_parse_metric_target(text, expected):
    assert K.parse_metric_target(text) == expected


# ---- threshold_analysis -------------------------------------------------------------------------------------
def test_threshold_table_matches_a_direct_computation(train_ctx):
    out = train(train_ctx)
    t = thr(train_ctx, out.output_id)
    r = M.get_cv(train_ctx, out.output_id)
    y, p = r.y[r.covered], r.oof[r.covered][:, 1]
    assert len(t.points) == 99 and t.n_rows == int(r.covered.sum())
    assert t.positive_rate == pytest.approx(y.mean())
    for pt in (t.points[0], t.points[49], t.points[90]):  # thresholds 0.01, 0.50, 0.91
        flag = p >= pt.threshold
        tp = int((flag & (y == 1)).sum())
        assert pt.n_flagged == int(flag.sum())
        assert pt.recall == pytest.approx(tp / y.sum())
        if flag.any():
            assert pt.precision == pytest.approx(tp / flag.sum())
    assert t.default_point.threshold == 0.5
    recalls = [pt.recall for pt in t.points]
    assert all(
        a >= b - 1e-12 for a, b in zip(recalls, recalls[1:], strict=False)
    )  # raising the bar lowers recall
    assert t.best_f1.f1 == max(pt.f1 for pt in t.points if pt.f1 is not None)
    assert t.figure["data"] and t.positive_class == "1"


def test_no_target_recommends_the_best_f1_threshold(train_ctx):
    t = thr(train_ctx, train(train_ctx).output_id)
    assert t.target_kind is None and t.target_met is None
    assert t.recommended.threshold == t.best_f1.threshold


def test_recall_target_from_the_goal_gives_best_precision_among_qualifying_thresholds(train_ctx):
    out = train(train_ctx)
    t = thr(train_ctx, out.output_id, goal_text="predict y and keep recall at 80%")
    assert (t.target_kind, t.target_value, t.target_source, t.target_met) == ("recall", 0.8, "goal", True)
    assert t.recommended.recall >= 0.8
    qualifying = [p for p in t.points if p.recall is not None and p.recall >= 0.8 and p.precision is not None]
    assert t.recommended.precision == max(p.precision for p in qualifying)


def test_precision_target_gives_best_recall_among_qualifying_thresholds(train_ctx):
    t = thr(train_ctx, train(train_ctx).output_id, target_precision=0.6)
    assert (t.target_kind, t.target_source, t.target_met) == ("precision", "input", True)
    qualifying = [p for p in t.points if p.precision is not None and p.precision >= 0.6]
    assert t.recommended.precision >= 0.6
    assert t.recommended.recall == max(p.recall for p in qualifying)


def test_an_unreachable_target_is_reported_not_faked(train_ctx):
    t = thr(train_ctx, train(train_ctx).output_id, target_precision=1.0)
    assert t.target_met is False and "No threshold reaches" in t.recommended_reason


def test_explicit_input_overrides_the_goal_text(train_ctx):
    t = thr(train_ctx, train(train_ctx).output_id, goal_text="recall 90%", target_precision=0.7)
    assert t.target_kind == "precision" and t.target_source == "input"


def test_threshold_analysis_is_binary_only():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"a": rng.normal(size=300), "y": rng.choice(["x", "y", "z"], 300).tolist()})
    ctx = ToolContext.from_frame(df, target="y", task_type="multiclass")
    out = M.train_cv(ctx, M.TrainCVInput(family="linear", folds=3))
    with pytest.raises(ValueError, match="binary"):
        thr(ctx, out.output_id)


# ---- calibration_check --------------------------------------------------------------------------------------
def test_brier_score_and_bins_match_a_direct_computation(train_ctx):
    out = train(train_ctx, "linear")
    c = K.calibration_check(train_ctx, K.CalibrationCheckInput(cv_ref=out.output_id, n_bins=10))
    r = M.get_cv(train_ctx, out.output_id)
    y, p = r.y[r.covered], r.oof[r.covered][:, 1]
    assert c.brier == pytest.approx(brier_score_loss(y, p))
    assert c.brier_reference == pytest.approx(y.mean() * (1 - y.mean()))
    assert c.brier_skill == pytest.approx(1 - c.brier / c.brier_reference)
    assert sum(b.count for b in c.bins) == c.n_rows == int(r.covered.sum())
    assert c.ece == pytest.approx(
        sum(b.count / c.n_rows * abs(b.observed_rate - b.mean_predicted) for b in c.bins)
    )
    assert c.verdict in ("well_calibrated", "moderately_calibrated", "poorly_calibrated")
    assert c.positive_class == "1" and c.figure["data"]


def test_calibration_verdict_bands(train_ctx):
    out = train(train_ctx, "linear")
    c = K.calibration_check(train_ctx, K.CalibrationCheckInput(cv_ref=out.output_id))
    expected = (
        "well_calibrated"
        if c.ece <= K.ECE_WELL
        else "moderately_calibrated"
        if c.ece <= K.ECE_MODERATE
        else "poorly_calibrated"
    )
    assert c.verdict == expected


def test_calibration_works_for_multiclass_and_rejects_regression():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 2))
    y = np.where(x[:, 0] > 0.5, "hi", np.where(x[:, 0] < -0.5, "lo", "mid"))
    ctx = ToolContext.from_frame(
        pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "y": y.tolist()}), target="y", task_type="multiclass"
    )
    out = M.train_cv(ctx, M.TrainCVInput(family="linear", folds=3))
    c = K.calibration_check(ctx, K.CalibrationCheckInput(cv_ref=out.output_id))
    assert c.task_type == "multiclass" and c.positive_class is None and 0 < c.brier < 2
    assert sum(b.count for b in c.bins) == c.n_rows

    reg = ToolContext.from_frame(
        pl.DataFrame({"a": x[:, 0], "y": x[:, 1]}), target="y", task_type="regression"
    )
    ro = M.train_cv(reg, M.TrainCVInput(family="linear", folds=3))
    with pytest.raises(ValueError, match="classification"):
        K.calibration_check(reg, K.CalibrationCheckInput(cv_ref=ro.output_id))
