"""Tuning diagnostics: one-SE rule (synthetic curves), overfit gap, validation/learning curves, Optuna."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from dsagent.tools import modeling as M
from dsagent.tools import tuning as T

SMALL_GRID = [5, 10, 20, 40]


# ---- recommend_from_curve: the one-standard-error rule
# ------------------------------------------------------------
PLATEAU_VALUES = [10, 20, 50, 100, 200, 400]
PLATEAU_MEANS = [0.70, 0.80, 0.88, 0.900, 0.905, 0.906]  # climbs, then plateaus
PLATEAU_STDS = [0.02] * 6  # SE = 0.02 / sqrt(5) = 0.0089


def rule(values=None, means=None, stds=None, folds=5, hib=True, param="n_estimators"):
    return T.one_se_rule(
        param, values or PLATEAU_VALUES, means or PLATEAU_MEANS, stds or PLATEAU_STDS, folds, hib, "roc_auc"
    )


def test_plateau_picks_a_smaller_n_estimators_than_the_argmax():
    r = rule()
    assert r.best_value == 400 and r.best_score == pytest.approx(0.906)
    assert r.recommended_value == 100 < r.best_value  # 0.900 is within one SE (0.0089) of 0.906
    assert r.chose_simpler
    assert r.best_se == pytest.approx(0.02 / np.sqrt(5))
    assert r.threshold == pytest.approx(0.906 - 0.02 / np.sqrt(5))
    # the reason is plain words and states both numbers
    assert (
        "n_estimators=100" in r.reason and "n_estimators=400" in r.reason and "one-standard-error" in r.reason
    )


def test_recommend_from_curve_tool_wraps_the_rule():
    from dsagent.core.context import ToolContext
    from tests.conftest import small_frame

    ctx = ToolContext.from_frame(small_frame(), target="y", task_type="binary")
    out = T.recommend_from_curve(
        ctx,
        T.RecommendInput(
            param="n_estimators",
            values=PLATEAU_VALUES,
            cv_mean=PLATEAU_MEANS,
            cv_std=PLATEAU_STDS,
            n_folds=5,
            higher_is_better=True,
            metric="roc_auc",
        ),
    )
    assert out.recommended_value == 100 and out.best_value == 400
    assert "Recommended n_estimators=100 (best was 400)" in out.summary


def test_steep_curve_keeps_the_best_value():
    r = rule(means=[0.60, 0.70, 0.80, 0.88, 0.95, 0.99], stds=[0.005] * 6)
    assert r.recommended_value == r.best_value == 400 and not r.chose_simpler
    assert r.best_is_grid_edge and "may still be improving" in r.reason


def test_interior_peak_with_overfitting_picks_the_simplest_good_depth():
    # depth 3..5 equally good, 8+ overfits
    r = rule(
        values=[1, 2, 3, 4, 5, 8],
        means=[0.70, 0.84, 0.900, 0.903, 0.901, 0.85],
        stds=[0.015] * 6,
        param="max_depth",
    )
    assert r.best_value == 4 and r.recommended_value == 3 and not r.best_is_grid_edge


def test_lower_is_better_metric_uses_the_mirror_image_rule():
    # rmse falls then plateaus: the simplest value within one SE of the LOWEST error wins
    r = T.one_se_rule(
        "num_leaves", [4, 8, 16, 31], [900.0, 520.0, 505.0, 500.0], [30.0] * 4, 5, False, "rmse"
    )
    # threshold = 500 + 13.4: 505 (leaves=16) qualifies, 520 (leaves=8) does not
    assert (
        r.best_value == 31
        and r.recommended_value == 16
        and r.threshold == pytest.approx(500 + 30 / np.sqrt(5))
    )
    assert "lowest" in r.reason and "or lower" in r.reason


def test_rule_is_deterministic_and_ignores_nan_and_breaks_ties_to_the_smaller_value():
    a = rule(means=[0.8, float("nan"), 0.9, 0.9, 0.9, 0.9])
    b = rule(means=[0.8, float("nan"), 0.9, 0.9, 0.9, 0.9])
    assert a == b and a.best_value == 50 and a.recommended_value == 50  # tie among 50..400 -> smallest
    assert "smallest value tried" not in a.reason
    low = rule(means=[0.90, 0.90, 0.90, 0.90, 0.90, 0.90])
    assert low.recommended_value == 10 and "smallest value tried" in low.reason
    with pytest.raises(ValueError):
        rule(means=[float("nan")] * 6)
    with pytest.raises(ValueError):
        T.one_se_rule("p", [1], [0.5], [0.1], 5, True, "m")


# ---- overfit_gap
# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("train", "cv", "level"),
    [
        (0.91, 0.90, "none"),
        (0.93, 0.90, "mild"),
        (0.97, 0.90, "moderate"),
        (1.0, 0.85, "high"),
        (1.0, 0.70, "severe"),
    ],
)
def test_overfit_gap_severity_for_score_metrics(train, cv, level):
    g = T.assess_gap(train, cv, 0.01, True, "roc_auc")
    assert g.severity == level and g.gap == pytest.approx(train - cv)


@pytest.mark.parametrize(
    ("train", "cv", "level"),
    [
        (98.0, 100.0, "none"),
        (90.0, 100.0, "mild"),
        (80.0, 100.0, "moderate"),
        (50.0, 100.0, "high"),
        (20.0, 100.0, "severe"),
    ],
)
def test_overfit_gap_severity_for_error_metrics_is_relative(train, cv, level):
    g = T.assess_gap(train, cv, 1.0, False, "rmse")
    assert g.severity == level and g.relative_gap == pytest.approx((cv - train) / cv)


def test_overfit_gap_noise_flag_and_better_cv_than_train():
    assert T.assess_gap(0.905, 0.90, 0.01, True, "roc_auc").within_cv_noise
    g = T.assess_gap(0.80, 0.85, 0.01, True, "roc_auc")  # CV better than train: nothing to worry about
    assert g.severity == "none" and g.gap < 0


def test_overfit_gap_tool_from_a_cv_result_and_from_numbers(train_ctx):
    a = M.train_cv(train_ctx, M.TrainCVInput(family="random_forest", params={"n_estimators": 20}, folds=3))
    out = T.overfit_gap(train_ctx, T.OverfitGapInput(cv_ref=a.ref))
    assert out.train_score == pytest.approx(a.train_mean) and out.cv_score == pytest.approx(a.mean)
    assert out.severity in {"moderate", "high", "severe"}  # an unpruned forest memorizes its training rows
    again = T.overfit_gap(
        train_ctx,
        T.OverfitGapInput(train_score=0.99, cv_score=0.7, metric="roc_auc", higher_is_better=True),
    )
    assert again.severity == "severe"
    with pytest.raises(ValueError, match="Give cv_ref"):
        T.overfit_gap(train_ctx, T.OverfitGapInput(train_score=0.9))


# ---- validation_curve
# --------------------------------------------------------------------------------------------------
def vc(ctx, family="lightgbm", param="n_estimators", values=None, **params):
    return T.validation_curve(
        ctx,
        T.ValidationCurveInput(
            family=family, param=param, values=values or SMALL_GRID, params=params, folds=3
        ),
    )


def test_n_estimators_curve_has_train_and_cv_with_bands_and_marks_the_recommendation(train_ctx):
    out = vc(train_ctx, learning_rate=0.2)
    assert out.values == SMALL_GRID and out.metric == "roc_auc" and out.folds == 3
    for series in (out.train_mean, out.train_std, out.cv_mean, out.cv_std, out.cv_se):
        assert len(series) == 4
    assert out.train_mean[-1] > out.train_mean[0]  # more trees fit the training rows better
    assert out.recommendation.recommended_value in SMALL_GRID
    assert out.cv_se[0] == pytest.approx(out.cv_std[0] / np.sqrt(3))
    assert out.overfit_at_recommended.metric == "roc_auc"
    # the chart: train + CV lines with std bands, the recommended point marked, and a vertical rule
    fig = out.figure
    names = [t.get("name") for t in fig["data"]]
    assert "train" in names and "cross-validation" in names
    star = next(t for t in fig["data"] if str(t.get("name", "")).startswith("recommended"))
    assert star["marker"]["symbol"] == "star" and star["x"] == [out.recommendation.recommended_value]
    assert star["y"] == [pytest.approx(out.recommendation.recommended_score)]
    assert any(t.get("fill") == "toself" for t in fig["data"])  # std bands
    assert fig["layout"]["shapes"], "a vertical line marks the recommended value"
    assert json.dumps(fig)


def test_staged_prediction_equals_training_that_many_trees(train_ctx):
    """The n_estimators curve fits once at the largest size; its score at n must equal a model trained with
    n."""
    out = vc(train_ctx, learning_rate=0.2)
    direct = M.train_cv(
        train_ctx,
        M.TrainCVInput(family="lightgbm", params={"n_estimators": 20, "learning_rate": 0.2}, folds=3),
    )
    assert out.cv_mean[SMALL_GRID.index(20)] == pytest.approx(direct.mean, abs=1e-9)
    assert out.train_mean[SMALL_GRID.index(20)] == pytest.approx(direct.train_mean, abs=1e-9)


def test_random_forest_and_xgboost_curves(train_ctx):
    rf = vc(train_ctx, "random_forest", "n_estimators", [3, 10, 30])
    assert len(rf.cv_mean) == 3 and rf.train_mean[-1] > 0.9
    xgb = vc(train_ctx, "xgboost", "max_depth", [1, 2, 4], n_estimators=10)
    assert xgb.param == "max_depth" and xgb.train_mean[-1] >= xgb.train_mean[0]


def test_depth_and_leaves_curves_with_lightgbm_notes(train_ctx):
    d = vc(train_ctx, param="max_depth", values=[1, 2, 3, 6, 8], n_estimators=20)
    assert any("num_leaves=31 caps tree size" in n for n in d.notes)
    lv = vc(train_ctx, param="num_leaves", values=[2, 4, 8, 16], n_estimators=20, max_depth=3)
    assert any("max_depth=3" in n for n in lv.notes)
    assert lv.train_mean[-1] >= lv.train_mean[0] - 0.02


def test_unsupported_combinations_and_bad_grids_are_rejected(train_ctx):
    with pytest.raises(ValueError, match="does not support"):
        vc(train_ctx, "xgboost", "num_leaves")
    with pytest.raises(ValueError, match="between 2 and 12"):
        vc(train_ctx, values=[5])
    with pytest.raises(ValidationError):
        T.ValidationCurveInput(family="linear", param="n_estimators")  # not a tunable tree family
    with pytest.raises(ValidationError):
        T.ValidationCurveInput(family="lightgbm", param="learning_rate")


def test_curve_works_for_regression_where_lower_is_better():
    from tests.tools.test_modeling import reg_ctx

    ctx = reg_ctx()
    out = vc(ctx, learning_rate=0.3)
    assert out.metric == "rmse" and not out.higher_is_better
    assert out.cv_mean[-1] < out.cv_mean[0]  # more trees reduce the error early on
    assert "lower is better" in out.figure["layout"]["yaxis"]["title"]["text"]


def test_curve_output_is_reproducible(train_ctx):
    assert vc(train_ctx, learning_rate=0.2).cv_mean == vc(train_ctx, learning_rate=0.2).cv_mean


# ---- learning_curve
# --------------------------------------------------------------------------------------------------------
def test_learning_curve_uses_growing_nested_training_sets(train_ctx):
    out = T.learning_curve(
        train_ctx,
        T.LearningCurveInput(
            family="lightgbm", params={"n_estimators": 15}, fractions=[0.25, 0.5, 1.0], folds=3
        ),
    )
    assert out.n_train_rows == sorted(out.n_train_rows) and out.n_train_rows[-1] > out.n_train_rows[0] * 3
    assert len(out.cv_mean) == len(out.train_mean) == 3
    assert out.train_mean[-1] >= out.cv_mean[-1]  # train score is at least the held-out score
    assert out.cv_mean[-1] >= out.cv_mean[0] - 0.05
    assert isinstance(out.still_improving, bool) and "training rows" in out.verdict
    assert out.data_size_recommendation.param == "training_rows"
    assert any(t.get("name") == "train" for t in out.figure["data"])
    with pytest.raises(ValueError, match="fractions"):
        T.learning_curve(train_ctx, T.LearningCurveInput(fractions=[1.0]))


def test_learning_curve_on_time_ordered_folds_uses_recent_rows(bench_runs):
    ctx = bench_runs("temporal_default")
    out = T.learning_curve(
        ctx,
        T.LearningCurveInput(family="lightgbm", params={"n_estimators": 10}, fractions=[0.5, 1.0], folds=3),
    )
    assert out.folds == 3 and out.n_train_rows[0] < out.n_train_rows[1]


# ---- optuna ---------------------------------------------------------------------------------
def search(ctx, n=5, **kw):
    return T.optuna_search(ctx, T.OptunaSearchInput(family="lightgbm", n_trials=n, folds=3, **kw))


def test_optuna_search_respects_caps_and_registers_a_cv_result(train_ctx):
    out = search(train_ctx, 5)
    assert out.n_complete + out.n_pruned == len(out.trials) == 5 and out.n_complete >= 1
    assert out.n_trials_requested == 5 and not out.timed_out
    assert set(out.best_params) >= {"n_estimators", "learning_rate", "num_leaves", "max_depth"}
    cv = M.get_cv(train_ctx, out.ref)  # the best params, fully scored: usable by shap / final evaluation
    assert cv.mean == pytest.approx(out.best_cv_mean) and cv.params == out.best_params
    assert "optimistic" in out.note
    with pytest.raises(ValidationError):
        T.OptunaSearchInput(family="lightgbm", n_trials=31)  # hard cap of 30


def test_optuna_is_seeded(train_ctx):
    a, b = search(train_ctx, 4), search(train_ctx, 4)
    assert a.best_params == b.best_params and [t.value for t in a.trials] == [t.value for t in b.trials]
    c = search(train_ctx, 4, seed=99)
    assert [t.params for t in c.trials] != [t.params for t in a.trials]


def test_optuna_trial_cap_follows_config_and_timeout_stops_the_study(train_ctx):
    train_ctx.limits = train_ctx.limits.model_copy(
        update={"tuning": train_ctx.limits.tuning.model_copy(update={"optuna_max_trials": 3})}
    )
    assert len(search(train_ctx, 10).trials) == 3
    train_ctx.limits = train_ctx.limits.model_copy(
        update={"tuning": train_ctx.limits.tuning.model_copy(update={"optuna_max_trials": 50})}
    )
    slow = T.optuna_search(
        train_ctx,
        T.OptunaSearchInput(family="random_forest", n_trials=30, folds=3, timeout_s=1),
    )
    assert slow.timed_out and len(slow.trials) < 30 and slow.n_complete >= 1


def test_optuna_pruning_drops_clearly_bad_trials_early(train_ctx):
    out = search(train_ctx, 12)
    pruned = [t for t in out.trials if t.state == "pruned"]
    assert out.n_pruned == len(pruned) >= 1
    assert all(t.folds_scored < 3 for t in pruned)  # stopped before scoring every fold
    assert all(t.folds_scored == 3 for t in out.trials if t.state == "complete")


def test_optuna_plots_history_and_importances(train_ctx):
    out = search(train_ctx, 10)
    plots = T.optuna_plots(train_ctx, T.OptunaPlotsInput(ref=out.ref))
    names = [t["name"] for t in plots.history_figure["data"]]
    assert {"trial", "best so far"} <= set(names) and any(n.startswith("best (trial") for n in names)
    assert json.dumps(plots.history_figure)
    if plots.importances:
        assert plots.importance_figure["data"][0]["type"] == "bar"
        assert sum(i.importance for i in plots.importances) == pytest.approx(1.0, abs=1e-6)
    else:
        assert plots.importance_note
    with pytest.raises(KeyError, match="No Optuna study"):
        T.optuna_plots(train_ctx, T.OptunaPlotsInput(ref="nope"))


def test_optuna_never_touches_the_test_split(run_ctx, small_run):
    search(run_ctx, 3)
    T.validation_curve(
        run_ctx, T.ValidationCurveInput(family="lightgbm", param="n_estimators", values=[5, 10], folds=3)
    )
    assert small_run.dataset.split.final_eval_done is False
