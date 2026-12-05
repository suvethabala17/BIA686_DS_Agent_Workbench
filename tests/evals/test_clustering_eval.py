"""The clustering evaluation: ground truth in the manifest and the scoring, on the no-LLM recipe."""

from __future__ import annotations

from dsagent.evals.agent_eval import parse_datasets
from dsagent.evals.clustering_eval import evaluate, markdown


def test_manifest_has_the_three_clustering_benchmarks(manifest, bench_dir):
    truth = {d.name: d.true_k for d in manifest.clustering()}
    assert truth == {"segments_four": 4, "segments_overlap": 3, "uniform_noise": None}
    assert all(d.target is None for d in manifest.clustering())
    assert all((bench_dir / d.labels_file).exists() for d in manifest.clustering() if d.true_k)
    assert not set(truth) & set(parse_datasets("all", manifest))


def test_autopilot_scores_the_noise_and_the_planted_segments(manifest, bench_dir, tmp_path):
    two = manifest.model_copy(
        update={"datasets": [d for d in manifest.clustering() if d.name != "segments_overlap"]}
    )
    scores = {s.dataset: s for s in evaluate(["autopilot"], bench_dir, tmp_path, manifest=two)}
    four, noise = scores["segments_four"], scores["uniform_noise"]
    assert four.chosen_k == 4 and four.ari > 0.97 and four.correct and four.completed and four.signed_off
    assert (
        noise.chosen_k is None and noise.reports_no_structure and noise.correct and noise.segments_named == 0
    )
    assert "no clusters" in markdown(list(scores.values())) and four.cost_usd == 0
