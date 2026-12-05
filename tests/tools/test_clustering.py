"""Clustering tools: preprocessing, the k tools, the recommendation rule, profiles, charts and the noise case.
Planted data only; no LLM."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import adjusted_rand_score

import dsagent.tools.clustering as cl
from dsagent.core.context import ToolContext
from dsagent.evals.benchmarks import BASE_SEED, gen_segments_four, gen_uniform_noise


def ctx_for(df: pl.DataFrame) -> ToolContext:
    return ToolContext.from_frame(df, task_type="clustering")


def row(
    k: int, sil: float, *, stability: float = 0.95, excess: float | None = None, min_share: float = 0.1
) -> dict:
    """One ``choose_k`` row with the same scores for k-means and the mixture."""
    base = {
        "silhouette": sil,
        "stability": stability,
        "null_silhouette": 0.2,
        "excess": sil - 0.2 if excess is None else excess,
        "min_share": min_share,
        "max_share": 0.5,
    }
    return {"k": k, **base, **{f"gmm_{n}": v for n, v in base.items()}}


# ---- the rule (pure) --------------------------------------------------------------------------------------
def test_rule_prefers_the_smallest_k_within_tolerance_of_the_best():
    rows = [row(2, 0.40), row(3, 0.59), row(4, 0.60), row(5, 0.50)]
    chosen, eligible, best = cl.apply_k_rule(rows, "kmeans")
    assert chosen["k"] == 3 and best == 0.60 and eligible == [2, 3, 4, 5]
    assert cl.apply_k_rule(rows, "kmeans", tolerance=0.001)[0]["k"] == 4


@pytest.mark.parametrize(
    "bad",
    [{"stability": 0.5}, {"excess": 0.01}, {"min_share": 0.005}],
    ids=["unstable", "like-noise", "tiny-group"],
)
def test_rule_skips_a_better_k_that_is_not_eligible(bad):
    chosen, eligible, _ = cl.apply_k_rule([row(2, 0.45), row(3, 0.90, **bad)], "kmeans")
    assert chosen["k"] == 2 and eligible == [2]


def test_rule_says_nothing_when_no_k_is_eligible():
    rows = [row(2, 0.12), row(3, 0.30, stability=0.3)]
    assert cl.apply_k_rule(rows, "kmeans") == (None, [], None)
    assert cl.pick_clustering(rows)[:2] == (None, None)


def test_rule_keeps_kmeans_unless_the_mixture_is_clearly_better():
    rows = [row(2, 0.50)]
    rows[0]["gmm_silhouette"] = 0.51
    assert cl.pick_clustering(rows)[0] == "kmeans"
    rows[0]["gmm_silhouette"] = 0.60
    assert cl.pick_clustering(rows)[0] == "gmm"


# ---- planted segments ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def planted():
    df, _, truth = gen_segments_four(BASE_SEED + 100)
    ctx = ctx_for(df)
    scores = cl.choose_k(ctx, cl.ChooseKInput(k_max=6))
    rec = cl.recommend_k(ctx, cl.RecommendKInput(choose_k_ref=scores.output_id))
    fit = cl.cluster_kmeans(ctx, cl.ClusterKMeansInput(k=rec.k))
    return ctx, truth, scores, rec, fit


def test_preprocessing_scales_numbers_and_leaves_out_ids_and_constants(planted):
    ctx = planted[0]
    prep = cl.prepare_matrix(ctx)
    assert "customer_id" not in prep.inputs and "currency" not in prep.inputs and "plan" in prep.categorical
    numeric = prep.Z[:, : len(prep.numeric)]
    assert np.allclose(numeric.mean(0), 0, atol=1e-6) and np.allclose(numeric.std(0), 1, atol=1e-6)
    out = cl.cluster_preprocess(ctx, cl.ClusterPreprocessInput(exclude=["age"]))
    assert "age" not in cl.prepare_matrix(ctx, ["age"]).inputs and out.output_id


def test_choose_k_scores_every_k_and_the_rule_finds_four(planted):
    ctx, truth, scores, rec, fit = planted
    assert [r.k for r in scores.rows] == [2, 3, 4, 5, 6]
    assert all(r.inertia > 0 and 0 <= r.stability <= 1 and r.davies_bouldin > 0 for r in scores.rows)
    assert rec.meaningful and rec.k == 4 and "stability" in rec.reason
    assert adjusted_rand_score(truth, ctx.cache["__cluster_labels__"][fit.output_id]) > 0.97
    assert cl.ground_truth_ari(ctx, fit.output_id, pl.Series(truth)) > 0.97
    assert [s.size for s in fit.sizes] == sorted((s.size for s in fit.sizes), reverse=True)


def test_other_algorithms_run_and_compare(planted):
    ctx, _, _, rec, fit = planted
    gmm = cl.cluster_gmm(ctx, cl.ClusterGMMInput(k=rec.k, compare_ref=fit.output_id))
    assert gmm.k == 4 and gmm.bic is not None and gmm.agreement_ari > 0.9
    hdb = cl.cluster_hdbscan(ctx, cl.ClusterHDBSCANInput(compare_ref=fit.output_id))
    assert hdb.k >= 2 and 0 <= hdb.noise_share < 0.5


def test_profiles_embedding_and_charts(planted):
    ctx, _, scores, rec, fit = planted
    prof = cl.cluster_profiles(ctx, cl.ClusterProfilesInput(labels_ref=fit.output_id))
    assert prof.k == 4 and sum(c.size for c in prof.clusters) == prof.n_rows
    assert abs(sum(c.share for c in prof.clusters) - 1) < 1e-9
    assert all(c.distinguishing and c.headline for c in prof.clusters)
    keys = {(d.column, d.value) for c in prof.clusters for d in c.distinguishing if d.value}
    assert all({(s.column, s.value) for s in c.key_shares} == keys for c in prof.clusters)
    emb = cl.embedding_2d(ctx, cl.Embedding2DInput(labels_ref=fit.output_id))
    for fig in (
        cl.k_selection_chart(ctx, cl.KChartInput(choose_k_ref=scores.output_id, recommend_ref=rec.output_id)),
        cl.cluster_scatter(ctx, cl.ScatterInput(embedding_ref=emb.output_id)),
        cl.profile_heatmap(ctx, cl.HeatmapInput(profile_ref=prof.output_id)),
    ):
        assert fig.figure["data"]


def test_uniform_noise_is_reported_as_no_meaningful_clusters():
    df = gen_uniform_noise(BASE_SEED + 102)[0]
    ctx = ctx_for(df)
    scores = cl.choose_k(ctx, cl.ChooseKInput(k_max=6))
    rec = cl.recommend_k(ctx, cl.RecommendKInput(choose_k_ref=scores.output_id))
    assert not rec.meaningful and rec.k is None and rec.verdict == "no meaningful clusters"
    assert rec.reason.startswith("No meaningful clusters")
    chart = cl.k_selection_chart(
        ctx, cl.KChartInput(choose_k_ref=scores.output_id, recommend_ref=rec.output_id)
    )
    assert "no meaningful clusters" in chart.title
