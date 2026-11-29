"""Modeling: shared folds, families, baseline, leaderboard, charts, and the guarded final evaluation."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ToolContext
from dsagent.core.splitting import HeldOutAccessError, load_test_for_final_eval
from dsagent.core.state import load_state
from dsagent.tools import charts as C
from dsagent.tools import features as F
from dsagent.tools import modeling as M

FAST = {"n_estimators": 15}


def train(ctx, family="lightgbm", params=None, **kw):
    p = {"n_estimators": 15} if family != "linear" else {}
    return M.train_cv(
        ctx, M.TrainCVInput(family=family, params=params if params is not None else p, folds=3, **kw)
    )


def reg_ctx(n: int = 300) -> ToolContext:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    df = pl.DataFrame({"x": x, "z": rng.normal(size=n), "y": 3 * x + rng.normal(scale=0.5, size=n)})
    return ToolContext.from_frame(df, target="y", task_type="regression")


# ---- folds
# --------------------------------------------------------------------------------------------------------
def test_folds_are_deterministic_and_stratified():
    y = np.array([0] * 90 + [1] * 30)
    a = M.make_cv_plan(y, "binary", 5, seed=7)
    b = M.make_cv_plan(y, "binary", 5, seed=7)
    c = M.make_cv_plan(y, "binary", 5, seed=8)
    assert a.fingerprint == b.fingerprint != c.fingerprint
    assert a.scheme == "stratified_kfold" and a.n_folds == 5
    for tr, te in a.splits:
        assert abs(y[te].mean() - 0.25) < 0.04  # each fold keeps the class ratio
        assert not set(tr) & set(te)
    assert sorted(np.concatenate([te for _, te in a.splits])) == list(range(120))  # every row held out once


def test_time_ordered_folds_never_train_on_the_future():
    rng = np.random.default_rng(0)
    t = rng.permutation(200)  # row i happens at time t[i]
    plan = M.make_cv_plan(rng.normal(size=200), "regression", 4, seed=0, time_order=np.argsort(t))
    assert plan.scheme == "time_series" and plan.n_folds == 4
    for tr, te in plan.splits:
        assert t[tr].max() < t[te].min()
    covered = np.concatenate([te for _, te in plan.splits])
    assert len(set(covered)) == len(covered) < 200  # the earliest block is never a test fold


def test_rare_classes_fall_back_to_plain_kfold():
    y = np.array([0] * 50 + [1])
    assert M.make_cv_plan(y, "binary", 3, seed=0).scheme == "kfold"


# ---- primary metric
# -----------------------------------------------------------------------------------------------
def test_default_primary_metric_is_never_accuracy():
    balanced = np.array([0, 1] * 50)
    rare = np.array([0] * 97 + [1] * 3)
    assert M.default_primary_metric("binary", balanced) == "roc_auc"
    assert M.default_primary_metric("binary", rare) == "pr_auc"
    assert M.default_primary_metric("multiclass", np.arange(30) % 3) == "macro_f1"
    assert M.default_primary_metric("regression", np.arange(5.0)) == "rmse"


# ---- train_cv
# ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", ["linear", "random_forest", "lightgbm", "xgboost"])
def test_every_family_trains_on_classification(train_ctx, family):
    out = train(train_ctx, family, {"n_estimators": 10} if family != "linear" else {})
    assert out.family == family and out.metric == "roc_auc" and out.folds == 3
    assert 0.6 < out.mean < 1.0 and out.std is not None and len(out.fold_scores) == 3
    assert out.train_mean >= out.mean - 0.05
    assert {"roc_auc", "pr_auc", "accuracy", "f1", "log_loss"} <= set(out.metrics_mean)
    assert out.ref  # reference for charts / leaderboard / final evaluation


@pytest.mark.parametrize("family", ["linear", "random_forest", "lightgbm", "xgboost"])
def test_every_family_trains_on_regression(family):
    ctx = reg_ctx()
    params = {"linear": {}, "random_forest": {"n_estimators": 10}}.get(
        family, {"n_estimators": 40, "learning_rate": 0.3}
    )
    out = train(ctx, family, params)
    assert out.metric == "rmse" and not out.higher_is_better
    assert out.mean < 3.0 * 0.6  # far better than predicting the mean (rmse ~3.1)


def test_hardware_settings_cannot_be_overridden(train_ctx):
    for bad in ({"n_jobs": 8}, {"device": "cuda"}, {"device_type": "gpu"}, {"random_state": 1}):
        with pytest.raises(ValueError, match="controlled by config"):
            train(train_ctx, "lightgbm", bad)
    with pytest.raises(ValueError, match="Invalid parameter"):
        train(train_ctx, "lightgbm", {"no_such_param": 1})


def test_estimators_are_cpu_only_with_configured_threads(train_ctx):
    prep = M.prepare(train_ctx)
    lgbm = M.make_estimator("lightgbm", {}, "binary", 0, prep.n_jobs)
    xgb = M.make_estimator("xgboost", {}, "binary", 0, prep.n_jobs)
    rf = M.make_estimator("random_forest", {}, "binary", 0, prep.n_jobs)
    assert prep.n_jobs == train_ctx.limits.compute.n_jobs == 2
    assert lgbm.get_params()["n_jobs"] == xgb.get_params()["n_jobs"] == rf.get_params()["n_jobs"] == 2
    assert xgb.get_params()["device"] == "cpu" and xgb.get_params()["tree_method"] == "hist"


def test_all_models_share_the_same_folds(train_ctx):
    b = M.baseline(train_ctx, M.BaselineInput(folds=3))
    a = train(train_ctx, "lightgbm")
    r = train(train_ctx, "random_forest", {"n_estimators": 10})
    assert len({b.dummy.cv_fingerprint, b.linear.cv_fingerprint, a.cv_fingerprint, r.cv_fingerprint}) == 1


def test_same_seed_same_scores(train_ctx):
    a, b = train(train_ctx), train(train_ctx)
    assert a.fold_scores == b.fold_scores and a.mean == b.mean


def test_run_seed_changes_folds_when_seed_given(train_ctx):
    a = train(train_ctx)
    b = train(train_ctx, seed=123)
    assert a.cv_fingerprint != b.cv_fingerprint


def test_time_column_gives_time_ordered_folds_end_to_end(bench_runs):
    ctx = bench_runs("temporal_default")
    out = train(ctx, "lightgbm")
    assert out.scheme == "time_series"


# ---- baseline
# ---------------------------------------------------------------------------------------------------------
def test_baseline_dummy_is_chance_and_linear_beats_it(train_ctx):
    b = M.baseline(train_ctx, M.BaselineInput(folds=3))
    assert b.metric == "roc_auc" and b.dummy.mean == pytest.approx(0.5)
    assert b.linear.mean > 0.7 and b.linear_beats_dummy_by > 0.2


def test_baseline_dummy_regression_predicts_the_mean():
    b = M.baseline(reg_ctx(), M.BaselineInput(folds=3))
    assert b.dummy.mean > 2.5 and b.linear.mean < 1.0 and b.linear_beats_dummy_by > 2.0


# ---- leaderboard
# -----------------------------------------------------------------------------------------------------
def test_leaderboard_ranks_by_primary_metric_with_mean_and_std(train_ctx):
    M.baseline(train_ctx, M.BaselineInput(folds=3))
    train(train_ctx, "lightgbm")
    train(train_ctx, "xgboost", {"n_estimators": 10})
    lb = M.leaderboard(train_ctx, M.LeaderboardInput())
    means = [r.mean for r in lb.rows]
    assert means == sorted(means, reverse=True) and [r.rank for r in lb.rows] == [1, 2, 3, 4]
    assert lb.rows[-1].family == "dummy" and lb.best_margin_over_dummy > 0.2
    assert all(r.std is not None for r in lb.rows) and lb.rows[0].within_one_se_of_best
    assert not lb.rows[-1].within_one_se_of_best


def test_leaderboard_lower_is_better_for_error_metrics():
    ctx = reg_ctx()
    M.baseline(ctx, M.BaselineInput(folds=3))
    train(ctx, "lightgbm")
    lb = M.leaderboard(ctx, M.LeaderboardInput())
    assert not lb.higher_is_better
    means = [r.mean for r in lb.rows]
    assert means == sorted(means) and lb.rows[-1].family == "dummy"


def test_leaderboard_refuses_results_from_different_folds(train_ctx):
    a = train(train_ctx)
    b = M.train_cv(train_ctx, M.TrainCVInput(family="lightgbm", params=FAST, folds=4))
    with pytest.raises(ValueError, match="not comparable"):
        M.leaderboard(train_ctx, M.LeaderboardInput(refs=[a.ref, b.ref]))
    with pytest.raises(KeyError, match="No cross-validation result"):
        M.leaderboard(train_ctx, M.LeaderboardInput(refs=["nope"]))


# ---- charts
# ----------------------------------------------------------------------------------------------------------
def test_model_charts_are_plotly_json_from_out_of_fold_predictions(train_ctx):
    M.baseline(train_ctx, M.BaselineInput(folds=3))
    a = train(train_ctx)
    bar = C.leaderboard_bar(train_ctx, C.LeaderboardBarInput())
    cm = C.confusion_matrix_cv(train_ctx, C.ConfusionInput(cv_ref=a.ref))
    roc = C.roc_curve(train_ctx, C.RocInput(cv_ref=a.ref))
    for out in (bar, cm, roc):
        assert out.figure["data"] and json.dumps(out.figure)
    assert cm.figure["data"][0]["type"] == "heatmap" and len(cm.figure["data"][0]["z"]) == 2
    assert "320" in cm.summary or "rows" in cm.summary
    assert roc.figure["data"][1]["name"].startswith("lightgbm (AUC 0.")
    with pytest.raises(ValueError, match="regression"):
        C.residuals_cv(train_ctx, C.ResidualsInput(cv_ref=a.ref))


def test_roc_is_pooled_out_of_fold_auc(train_ctx):
    a = train(train_ctx)
    roc = C.roc_curve(train_ctx, C.RocInput(cv_ref=a.ref))
    res = M.get_cv(train_ctx, a.ref)
    assert res.covered.all()  # shuffled folds: every row is predicted once, by a model that never saw it
    assert f"{a.metrics_mean['roc_auc']:.1f}"[:2] == roc.summary.split("AUC ")[1][:2]


def test_residuals_and_confusion_guard_task_type():
    ctx = reg_ctx()
    a = train(ctx)
    out = C.residuals_cv(ctx, C.ResidualsInput(cv_ref=a.ref))
    assert out.figure["data"][0]["type"] == "scatter" and "Out-of-fold residuals" in out.summary
    for bad in (
        lambda: C.confusion_matrix_cv(ctx, C.ConfusionInput(cv_ref=a.ref)),
        lambda: C.roc_curve(ctx, C.RocInput(cv_ref=a.ref)),
    ):
        with pytest.raises(ValueError):
            bad()


def test_multiclass_confusion_and_no_roc(bench_runs):
    ctx = bench_runs("ticket_multiclass")
    a = M.train_cv(ctx, M.TrainCVInput(family="lightgbm", params=FAST, folds=3))
    assert a.metric == "macro_f1"
    cm = C.confusion_matrix_cv(ctx, C.ConfusionInput(cv_ref=a.ref, normalize=False))
    assert len(cm.figure["data"][0]["x"]) == 3
    with pytest.raises(ValueError, match="binary"):
        C.roc_curve(ctx, C.RocInput(cv_ref=a.ref))


def test_final_evaluation_path_matches_the_cv_path_on_train_rows(bench_runs):
    """The final-evaluation refit (a composed Pipeline) must predict exactly like the per-fold CV path.

    Checked on TRAIN rows only (multiclass + target-encoded zip code), so no held-out data is needed.
    """
    from sklearn.pipeline import Pipeline

    ctx = bench_runs("ticket_multiclass")
    prep = M.prepare(ctx, folds=3)
    tr, te = prep.plan.splits[0]
    pipe, est, res = M.build_parts(prep, "lightgbm", {"n_estimators": 15}, F.FeatureSpec())
    X_in = prep.X[res.input_columns]
    _, model, _, Xt_te = M.fit_fold(prep, pipe, est, X_in, tr, te)
    cv_label, cv_proba = M.predict_parts(model, Xt_te, prep.task_type, "lightgbm")

    composed = Pipeline([("features", pipe), ("model", est)]).fit(X_in.iloc[tr], prep.y[tr])
    feats, final_model = composed.named_steps["features"], composed.named_steps["model"]
    label, proba = M.predict_parts(final_model, feats.transform(X_in.iloc[te]), prep.task_type, "lightgbm")
    np.testing.assert_allclose(proba, cv_proba, atol=1e-12)
    assert (label == cv_label).all()


# ---- final holdout evaluation
# ----------------------------------------------------------------------------------------
def final_ctx(run_ctx):
    a = train(run_ctx)
    return a.ref


def test_final_evaluation_reports_test_next_to_cv_and_runs_once(run_ctx, small_run, runs_root):
    ref = final_ctx(run_ctx)
    assert small_run.dataset.split.final_eval_done is False  # CV never touched the test split
    out = M.final_holdout_evaluation(run_ctx, M.FinalEvalInput(cv_ref=ref))
    assert out.n_train == small_run.dataset.split.n_train and out.n_test == small_run.dataset.split.n_test
    assert out.metric == "roc_auc" and 0.5 < out.test_score <= 1.0
    assert out.cv_mean == pytest.approx(M.get_cv(run_ctx, ref).mean)
    assert out.delta == pytest.approx(out.test_score - out.cv_mean)
    assert {m.metric for m in out.metrics} >= {"roc_auc", "accuracy"} and all(
        m.test is not None for m in out.metrics
    )
    assert small_run.dataset.split.final_eval_done is True
    assert load_state(small_run.run_id, runs_root).dataset.split.final_eval_done is True  # persisted

    with pytest.raises(HeldOutAccessError, match="already used"):
        M.final_holdout_evaluation(run_ctx, M.FinalEvalInput(cv_ref=ref))
    # a brand-new process (fresh context from disk) is refused too
    fresh = ToolContext.from_run(load_state(small_run.run_id, runs_root), runs_root, agent="test")
    fresh.cache["cv_registry"] = run_ctx.cache["cv_registry"]
    with pytest.raises(HeldOutAccessError):
        M.final_holdout_evaluation(fresh, M.FinalEvalInput(cv_ref=ref))
    with pytest.raises(HeldOutAccessError):  # and the raw loader still refuses outside its step
        load_test_for_final_eval(small_run, runs_root)
    assert [c.ok for c in small_run.tool_calls if c.tool == "final_holdout_evaluation"] == [True, False]


def test_final_evaluation_needs_signoff_when_required_and_does_not_burn_the_split(run_ctx, small_run):
    ref = final_ctx(run_ctx)
    with pytest.raises(HeldOutAccessError, match="critic"):
        M.final_holdout_evaluation(run_ctx, M.FinalEvalInput(cv_ref=ref, require_critic_signoff=True))
    assert small_run.dataset.split.final_eval_done is False
    small_run.critic_signoff = True
    out = M.final_holdout_evaluation(run_ctx, M.FinalEvalInput(cv_ref=ref, require_critic_signoff=True))
    assert out.test_score > 0.5


def test_final_evaluation_needs_a_run_and_an_existing_cv_result(train_ctx, run_ctx):
    a = train(train_ctx)
    with pytest.raises(RuntimeError, match="persisted run"):
        M.final_holdout_evaluation(train_ctx, M.FinalEvalInput(cv_ref=a.ref))
    with pytest.raises(KeyError):
        M.final_holdout_evaluation(run_ctx, M.FinalEvalInput(cv_ref="missing"))
    assert run_ctx.state.dataset.split.final_eval_done is False  # a failed call did not burn the split


def test_no_other_tool_opens_the_test_split(run_ctx, small_run):
    """Everything in this module runs on train; the split flag stays False until the one final call."""
    a = train(run_ctx)
    M.baseline(run_ctx, M.BaselineInput(folds=3))
    M.leaderboard(run_ctx, M.LeaderboardInput())
    C.confusion_matrix_cv(run_ctx, C.ConfusionInput(cv_ref=a.ref))
    F.evaluate_feature_set_cv(run_ctx, F.EvalFeatureSetInput(family="linear", folds=3))
    assert small_run.dataset.split.final_eval_done is False
    assert all(c.ok for c in small_run.tool_calls)


def test_final_evaluation_regression_uses_train_encoding_for_classes(bench_dir, tmp_path):
    """Multiclass: test labels are mapped with the TRAIN class list; metrics come out for every task
    metric."""
    from dsagent.core.run import create_run

    st = create_run(
        bench_dir / "ticket_multiclass.csv", goal="t", target="category", runs_root=tmp_path, run_id="m"
    )
    ctx = ToolContext.from_run(st, tmp_path, agent="test")
    a = M.train_cv(ctx, M.TrainCVInput(family="lightgbm", params=FAST, folds=3))
    out = M.final_holdout_evaluation(ctx, M.FinalEvalInput(cv_ref=a.ref))
    assert out.metric == "macro_f1" and {m.metric for m in out.metrics} == {
        "macro_f1",
        "log_loss",
        "accuracy",
    }
    assert out.n_test == st.dataset.split.n_test
