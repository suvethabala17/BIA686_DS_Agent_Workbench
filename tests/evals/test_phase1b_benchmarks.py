"""Phase 1B on the benchmark datasets: the modeling stack must behave sensibly on known data.

- clean_housing: the best model beats the dummy baseline by a clear margin.
- leaky_churn: with the leaky column CV AUC is near-perfect; after drop_columns it falls to a realistic level.
- imbalanced_fraud: the leaderboard's primary metric is pr_auc / roc_auc, never accuracy.
- temporal_default: a time column gives time-ordered folds that never train on the future.
"""

from __future__ import annotations

import pytest

from dsagent.core.context import ToolContext
from dsagent.tools import features as F
from dsagent.tools import modeling as M
from dsagent.tools import tuning as T


def gbm(ctx, spec=None, **extra):
    return M.train_cv(
        ctx,
        M.TrainCVInput(
            family="lightgbm",
            params={"n_estimators": 60, "learning_rate": 0.1},
            spec=spec or F.FeatureSpec(),
            folds=3,
            **extra,
        ),
    )


def test_clean_housing_best_model_beats_the_dummy_by_a_clear_margin(bench_runs):
    ctx = bench_runs("clean_housing")
    b = M.baseline(ctx, M.BaselineInput(folds=3))
    g = gbm(ctx)
    lb = M.leaderboard(ctx, M.LeaderboardInput(refs=[b.dummy.ref, b.linear.ref, g.ref]))
    assert lb.metric == "rmse" and not lb.higher_is_better
    assert lb.rows[-1].family == "dummy"
    # RMSE at least 25% below the "predict the mean" baseline, and far outside fold noise
    assert lb.best_mean < 0.75 * lb.dummy_mean
    assert lb.best_margin_over_dummy > 10 * lb.rows[0].std
    assert lb.rows[0].within_one_se_of_best and not lb.rows[-1].within_one_se_of_best


def test_leak_matters_cv_is_near_perfect_with_it_and_realistic_without_it(bench_runs):
    ctx = bench_runs("leaky_churn")
    leaky = gbm(ctx)
    assert leaky.metric == "roc_auc" and leaky.mean > 0.99
    spec = F.drop_columns(ctx, F.DropColumnsInput(columns=["churn_risk_score"])).spec
    clean = gbm(ctx, spec=spec)
    assert 0.60 < clean.mean < 0.90  # a realistic churn model, not a perfect one
    assert leaky.mean - clean.mean > 0.12  # dropping the leak changed the score a lot
    assert "churn_risk_score" not in F.build_pipeline(ctx, F.BuildPipelineInput(spec=spec)).feature_names
    # and the leak is exactly what an overfit/optimism check would flag: the same folds, so a fair comparison
    assert leaky.cv_fingerprint == clean.cv_fingerprint


def test_imbalanced_fraud_leaderboard_is_not_ranked_by_accuracy(bench_runs):
    ctx = bench_runs("imbalanced_fraud")
    b = M.baseline(ctx, M.BaselineInput(folds=3))
    g = gbm(ctx)
    assert b.metric == g.metric == "pr_auc"
    lb = M.leaderboard(ctx, M.LeaderboardInput(refs=[b.dummy.ref, b.linear.ref, g.ref]))
    assert lb.metric in {"pr_auc", "roc_auc"} and lb.metric != "accuracy"
    # why: a dummy that always says "not fraud" is ~97% accurate but has no ranking power
    assert b.dummy.metrics_mean["accuracy"] > 0.95
    assert b.dummy.metrics_mean["roc_auc"] == pytest.approx(0.5)
    assert b.dummy.metrics_mean["pr_auc"] == pytest.approx(0.03, abs=0.01)
    assert lb.rows[0].family != "dummy" and lb.best_mean > 2 * lb.dummy_mean  # at least twice the base rate


def test_temporal_dataset_uses_time_ordered_folds_that_never_train_on_the_future(bench_runs):
    ctx = bench_runs("temporal_default")
    prep = M.prepare(ctx, folds=3)
    assert prep.plan.scheme == "time_series"
    t = ctx.df[ctx.time_column].cast(__import__("polars").Datetime("us")).to_numpy()
    for tr, te in prep.plan.splits:
        assert t[tr].max() <= t[te].min()
    assert gbm(ctx).scheme == "time_series"


def test_multiclass_benchmark_uses_macro_f1_and_beats_chance(bench_runs):
    ctx = bench_runs("ticket_multiclass")
    b = M.baseline(ctx, M.BaselineInput(folds=3))
    assert b.metric == "macro_f1" and b.linear.mean > b.dummy.mean + 0.15


def test_tuning_pipeline_on_a_benchmark_gives_a_recommendation(bench_runs):
    ctx = bench_runs("clean_housing")
    out = T.validation_curve(
        ctx,
        T.ValidationCurveInput(
            family="lightgbm",
            param="n_estimators",
            values=[10, 30, 60, 120],
            params={"learning_rate": 0.1},
            folds=3,
        ),
    )
    assert out.recommendation.recommended_value in out.values
    assert out.recommendation.recommended_value <= out.recommendation.best_value
    assert isinstance(ToolContext, type)


@pytest.mark.slow
def test_full_demo_runs_on_both_datasets(tmp_path):
    from dsagent.evals.demo_phase1b import run_demo_1b

    for name in ("clean_housing", "ticket_multiclass"):
        res = run_demo_1b(name, runs_root=tmp_path, run_id=f"slow-{name}", n_trials=6, quick=True)
        assert res.state.dataset.split.final_eval_done is True
        assert res.n_charts >= 8 and res.html_path.exists()
        assert res.leaderboard.rows[0].family != "dummy"
        assert res.final.metric == res.leaderboard.metric
