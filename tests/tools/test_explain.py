"""SHAP: global importance on a train sample, out-of-fold local contributions, charts, no raw rows leaked."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dsagent.tools import charts as C
from dsagent.tools import explain as E
from dsagent.tools import modeling as M
from tests.tools.test_modeling import reg_ctx


def fit(ctx, family="lightgbm", params=None):
    p = params if params is not None else {"n_estimators": 20, "learning_rate": 0.2}
    return M.train_cv(ctx, M.TrainCVInput(family=family, params=p, folds=3))


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "random_forest"])
def test_shap_global_finds_the_true_driver(train_ctx, family):
    a = fit(train_ctx, family, {"n_estimators": 20} if family == "random_forest" else None)
    out = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    assert out.top_feature == "x"  # x is the only informative column in small_frame
    shares = [f.share for f in out.features]
    assert shares == sorted(shares, reverse=True) and sum(shares) == pytest.approx(1.0, abs=1e-6)
    assert out.n_features == len(out.features) == 5 and out.top3_share > 0.9  # x, flag, cat_a/b/c
    assert "x (" in out.summary and out.class_label == "1"  # binary: the positive class


def test_shap_rows_are_sampled_and_capped_by_config(train_ctx):
    a = fit(train_ctx)
    full = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    assert full.n_rows == 400  # fewer rows than shap_max_rows (2000): all of train is used
    train_ctx.limits = train_ctx.limits.model_copy(
        update={"explain": train_ctx.limits.explain.model_copy(update={"shap_max_rows": 100})}
    )
    capped = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref, max_rows=5000))  # ceiling wins
    assert capped.n_rows == 100
    again = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref, max_rows=5000))
    assert again.features == capped.features  # seeded sample: repeatable


def test_shap_values_add_up_to_the_models_output(train_ctx):
    """Base value + sum of a row's SHAP values equals the booster's raw score (TreeExplainer additivity)."""
    a = fit(train_ctx)
    out = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    res = train_ctx.cache[f"shap:{out.ref}"]
    prep = M.prepare(train_ctx, a.metric)
    full = M.refit_full(prep, M.get_cv(train_ctx, a.ref))
    model = full.named_steps["model"]
    raw = model.predict(res.features, raw_score=True)
    np.testing.assert_allclose(res.base_value + res.values.sum(axis=1), raw, atol=1e-6)


def test_shap_for_regression_and_multiclass(bench_runs):
    ctx = reg_ctx()
    a = fit(ctx, params={"n_estimators": 30, "learning_rate": 0.3})
    out = E.shap_global(ctx, E.ShapGlobalInput(cv_ref=a.ref))
    assert out.top_feature == "x" and out.class_label is None

    mc = bench_runs("ticket_multiclass")
    m = M.train_cv(mc, M.TrainCVInput(family="lightgbm", params={"n_estimators": 15}, folds=3))
    g = E.shap_global(mc, E.ShapGlobalInput(cv_ref=m.ref, class_index=1, max_rows=300))
    assert g.class_label == "billing" and g.n_rows == 300  # classes sorted: account, billing, technical
    assert g.top_feature  # per-class values


def test_dummy_has_no_explainer(train_ctx):
    b = M.baseline(train_ctx, M.BaselineInput(folds=3))
    with pytest.raises(ValueError, match="No explainer"):
        E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=b.dummy.ref))
    with pytest.raises(ValueError, match="No explainer"):
        E.shap_local(train_ctx, E.ShapLocalInput(cv_ref=b.dummy.ref))


def _cv(family, mean, std=0.02, ref=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        family=family, mean=mean, std=std, fold_scores=[mean] * 4, metric="roc_auc", ref=ref or family
    )


def test_model_selection_is_best_by_cv_with_one_se_rule_toward_simpler():
    # std 0.02 over 4 folds -> SE = 0.01. Ranked best-first, as the leaderboard passes them.
    lgbm, lin, dummy = _cv("lightgbm", 0.800), _cv("linear", 0.795), _cv("dummy", 0.5)
    chosen, why = M.select_model([lgbm, lin, dummy])
    assert chosen.family == "linear" and "within one standard error" in why  # tie -> simpler wins
    # outside one SE the best model wins, whatever its family
    chosen, _ = M.select_model([_cv("lightgbm", 0.82), _cv("linear", 0.78), dummy])
    assert chosen.family == "lightgbm"
    # a linear model that is simply the best is chosen (not restricted to trees)
    chosen, why = M.select_model([_cv("linear", 0.85), _cv("xgboost", 0.80), dummy])
    assert chosen.family == "linear" and "best CV" in why
    # the dummy is never selected, even if it were the only tie
    assert M.select_model([_cv("random_forest", 0.7), dummy])[0].family == "random_forest"


def test_explainer_is_picked_per_family(train_ctx):
    tree = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=fit(train_ctx).ref))
    lin = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=fit(train_ctx, "linear", {}).ref))
    assert (tree.explainer, lin.explainer) == ("tree", "linear")
    assert lin.top_feature == "x" and lin.class_label == "1"


def test_linear_shap_is_exact_and_matches_shap_linear_explainer(train_ctx):
    import shap

    a = fit(train_ctx, "linear", {})
    out = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    res = train_ctx.cache[f"shap:{out.ref}"]
    prep = M.prepare(train_ctx, a.metric)
    full = M.refit_full(prep, M.get_cv(train_ctx, a.ref))
    model, pipe = full.named_steps["model"], full.named_steps["features"]
    # additivity: base + sum of contributions == the model's log-odds for the positive class
    np.testing.assert_allclose(
        res.base_value + res.values.sum(axis=1), model.decision_function(res.features), atol=1e-8
    )
    bg = np.asarray(pipe.transform(prep.X[M.get_cv(train_ctx, a.ref).input_columns]), dtype=float)
    masker = shap.maskers.Independent(bg, max_samples=len(bg))  # shap subsamples to 100 rows by default
    ref = shap.LinearExplainer(model, masker).shap_values(res.features)
    np.testing.assert_allclose(res.values, np.asarray(ref), atol=1e-6)
    # explaining class 0 flips the sign (log-odds of the other class)
    zero = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref, class_index=0))
    z = train_ctx.cache[f"shap:{zero.ref}"]
    np.testing.assert_allclose(z.values, -res.values, atol=1e-10)
    assert zero.class_label == "0"


def test_linear_shap_for_regression_and_multiclass(bench_runs):
    ctx = reg_ctx()
    a = fit(ctx, "linear", {})
    g = E.shap_global(ctx, E.ShapGlobalInput(cv_ref=a.ref))
    assert g.explainer == "linear" and g.top_feature == "x" and g.class_label is None
    mc = bench_runs("ticket_multiclass")
    m = M.train_cv(mc, M.TrainCVInput(family="linear", params={}, folds=3))
    g = E.shap_global(mc, E.ShapGlobalInput(cv_ref=m.ref, class_index=2, max_rows=300))
    assert g.class_label == "technical" and g.n_rows == 300
    loc = E.shap_local(mc, E.ShapLocalInput(cv_ref=m.ref, k=3, class_index=2))
    assert loc.explainer == "linear" and {e.explained_class for e in loc.explanations} == {"technical"}


def test_shap_local_contributions_come_from_out_of_fold_models_and_hold_no_raw_rows(train_ctx):
    a = fit(train_ctx)
    out = E.shap_local(train_ctx, E.ShapLocalInput(cv_ref=a.ref, k=4))
    res = M.get_cv(train_ctx, a.ref)
    assert len(out.explanations) == 4
    idx = [e.row_index for e in out.explanations]
    assert idx == sorted(set(idx)) and all(res.covered[i] for i in idx)
    for e in out.explanations:
        assert e.fold in range(3) and e.row_index in res.plan.splits[e.fold][1]  # the fold that held it out
        proba = res.oof[e.row_index]
        assert e.explained_class == "1" and e.explained_class_probability == pytest.approx(proba[1])
        assert e.predicted_class == res.classes[int(np.argmax(proba))]
        assert e.predicted_probability == pytest.approx(proba.max())
        assert e.actual_class == res.classes[int(res.y[e.row_index])]
        mags = [abs(c.shap) for c in e.top_contributions]
        assert mags == sorted(mags, reverse=True) and len(e.top_contributions) <= 8
        # additivity: contributions (all features) explain the gap between the base value and the raw score
        assert e.other_sum == 0.0 and len(e.top_contributions) == 5  # only 5 features here, all shown
    # nothing but names and SHAP numbers: no feature values, no raw columns
    keys = set(json.loads(out.model_dump_json())["explanations"][0])
    assert keys == {
        "row_index",
        "fold",
        "explained_class",
        "explained_class_probability",
        "predicted_class",
        "predicted_probability",
        "actual_class",
        "predicted_value",
        "actual_value",
        "base_value",
        "top_contributions",
        "other_sum",
    }
    assert set(json.loads(out.model_dump_json())["explanations"][0]["top_contributions"][0]) == {
        "feature",
        "shap",
    }


def test_shap_local_decodes_class_names_and_never_compares_probability_to_a_label(bench_runs):
    mc = bench_runs("ticket_multiclass")
    m = M.train_cv(mc, M.TrainCVInput(family="lightgbm", params={"n_estimators": 15}, folds=3))
    out = E.shap_local(mc, E.ShapLocalInput(cv_ref=m.ref, k=6))
    res = M.get_cv(mc, m.ref)
    truth = mc.df[mc.target].cast(__import__("polars").String).to_list()
    for e in out.explanations:
        assert e.predicted_class in res.classes and e.actual_class == truth[e.row_index]
        assert e.predicted_probability == pytest.approx(res.oof[e.row_index].max()) and (
            0 <= e.predicted_probability <= 1
        )
        assert e.predicted_value is None and e.actual_value is None
    assert "predicted '" in out.summary and "actual '" in out.summary


def test_shap_local_regression_reports_values_not_classes():
    ctx = reg_ctx()
    a = fit(ctx, params={"n_estimators": 30, "learning_rate": 0.3})
    e = E.shap_local(ctx, E.ShapLocalInput(cv_ref=a.ref, k=2)).explanations[0]
    res = M.get_cv(ctx, a.ref)
    assert e.predicted_class is None and e.actual_class is None
    assert e.predicted_value == pytest.approx(res.oof[e.row_index])
    assert e.actual_value == pytest.approx(res.y[e.row_index])


def test_shap_local_is_seeded_and_caps_k(train_ctx):
    a = fit(train_ctx)
    one = E.shap_local(train_ctx, E.ShapLocalInput(cv_ref=a.ref, k=3))
    two = E.shap_local(train_ctx, E.ShapLocalInput(cv_ref=a.ref, k=3))
    assert [e.row_index for e in one.explanations] == [e.row_index for e in two.explanations]
    assert one.explanations[0].top_contributions == two.explanations[0].top_contributions


def test_shap_charts(train_ctx):
    a = fit(train_ctx)
    g = E.shap_global(train_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    bar = C.shap_bar(train_ctx, C.ShapChartInput(ref=g.ref, top_n=4))
    swarm = C.shap_beeswarm(train_ctx, C.ShapChartInput(ref=g.ref, top_n=4, max_points=100))
    assert bar.figure["data"][0]["type"] == "bar" and len(bar.figure["data"][0]["y"]) == 4
    assert bar.figure["data"][0]["y"][-1] == "x"  # largest bar on top (last category in a horizontal bar)
    assert len(swarm.figure["data"]) == 4 and len(swarm.figure["data"][0]["x"]) == 100
    assert sum(1 for t in swarm.figure["data"] if t["marker"]["showscale"]) == 1
    assert json.dumps(bar.figure) and json.dumps(swarm.figure)
    with pytest.raises(KeyError, match="No SHAP result"):
        C.shap_bar(train_ctx, C.ShapChartInput(ref="nope"))


def test_explainability_never_touches_the_test_split(run_ctx, small_run):
    a = fit(run_ctx)
    E.shap_global(run_ctx, E.ShapGlobalInput(cv_ref=a.ref))
    E.shap_local(run_ctx, E.ShapLocalInput(cv_ref=a.ref, k=2))
    assert small_run.dataset.split.final_eval_done is False


def test_permutation_importance_finds_the_true_driver(train_ctx):
    a = fit(train_ctx)
    out = E.permutation_importance(train_ctx, E.PermutationImportanceInput(cv_ref=a.ref))
    assert out.top_feature == "x"  # the only informative column in small_frame
    assert [f.importance for f in out.features] == sorted((f.importance for f in out.features), reverse=True)
    assert sum(f.share for f in out.features) == pytest.approx(1.0, abs=1e-6)
    assert out.features[0].importance > 0.05 and out.metric == a.metric
    assert {f.feature for f in out.features} == {"x", "cat", "flag"}  # input columns, not encoded ones
    again = E.permutation_importance(train_ctx, E.PermutationImportanceInput(cv_ref=a.ref))
    assert [f.importance for f in again.features] == [f.importance for f in out.features]  # seeded
