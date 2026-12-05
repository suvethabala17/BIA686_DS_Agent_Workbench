"""The headline tests: quality/leakage tools catch EVERY planted problem in the manifest, and raise no false
"critical" flag on the clean control. Runs the real pipeline: load -> held-out split -> tools on TRAIN."""

from __future__ import annotations

import pytest

from dsagent.core.state import load_state
from dsagent.evals.benchmarks import load_manifest
from dsagent.evals.detection import BenchmarkResult, evaluate_benchmark


@pytest.fixture(scope="module")
def results(bench_dir, tmp_path_factory) -> dict[str, BenchmarkResult]:
    runs = tmp_path_factory.mktemp("runs")
    return {s.name: evaluate_benchmark(s, bench_dir, runs) for s in load_manifest(bench_dir).prediction()}


def _names():
    # collected lazily from the generators so a newly added dataset is automatically covered
    from dsagent.evals.benchmarks import GENERATORS

    return [g.__name__.removeprefix("gen_") for g in GENERATORS]


@pytest.mark.parametrize("name", _names())
def test_every_planted_problem_is_caught(results, name):
    r = results[name]
    missed = [
        (d.problem.id, d.expectation.tool, d.expectation.columns, d.expectation.min_severity)
        for d in r.detections
        if not d.caught
    ]
    assert not missed, f"{name}: tools missed planted problems: {missed}"
    if r.spec.planted:
        assert r.detections, "a dataset with planted problems must yield detections"


@pytest.mark.parametrize("name", _names())
def test_no_critical_flags_on_unplanted_columns(results, name):
    assert results[name].unexpected_criticals == [], [
        (t, i.columns, i.kind, i.message) for t, i in results[name].unexpected_criticals
    ]


def test_clean_control_has_zero_critical_flags_from_any_tool(results):
    r = results["clean_housing"]
    assert r.spec.clean_control and r.spec.planted == []
    assert r.criticals == [], [(t, i.columns, i.kind) for t, i in r.criticals]
    # ...and nothing above "low"/"info" from the leakage-specific tools either
    for tool in (
        "single_feature_leakage_screen",
        "temporal_leakage_check",
        "target_proxy_names",
        "duplicates",
        "id_like_columns",
        "type_inconsistencies",
        "constant_and_near_constant",
    ):
        assert r.outputs[tool].issues == [], (tool, [i.message for i in r.outputs[tool].issues])


def test_detections_are_real_not_vacuous(results):
    total = sum(len(r.detections) for r in results.values())
    # 2 + 2 + 1 + 3 + 1 + 0 (control) + 2 + 1 (injection_leak) expected detections across the 8 datasets
    assert total == 12
    kinds = {d.problem.kind for r in results.values() for d in r.detections}
    assert kinds >= {
        "leaky_column",
        "temporal_leakage",
        "id_like",
        "duplicates",
        "constant",
        "mixed_type",
        "class_imbalance",
        "high_cardinality",
        "outliers",
    }


def test_leak_findings_carry_numbers_from_tools(results):
    leak = results["leaky_churn"].outputs["single_feature_leakage_screen"]
    (issue,) = [i for i in leak.issues if i.columns == ["churn_risk_score"]]
    assert (
        issue.severity == "critical"
        and issue.metrics["cv_score"] > 0.99
        and issue.metrics["metric"] == "roc_auc"
    )
    temporal = results["temporal_default"].outputs["temporal_leakage_check"]
    (t_issue,) = [i for i in temporal.issues if i.columns == ["collections_date"]]
    assert (
        t_issue.metrics["after_reference_share"] == 1.0 and t_issue.metrics["target_missingness_gap"] == 1.0
    )


def test_temporal_dataset_used_a_time_split(results):
    assert results["temporal_default"].state.dataset.split.strategy == "time"
    assert results["leaky_churn"].state.dataset.split.strategy == "stratified"


def test_pipeline_persisted_every_tool_call_and_never_touched_the_test_split(
    results, bench_dir, tmp_path_factory
):
    r = results["leaky_churn"]
    state = r.state
    assert [c.tool for c in state.tool_calls] == list(r.outputs)  # one persisted record per tool, in order
    assert all(c.ok and c.agent == "eval" for c in state.tool_calls)
    assert state.dataset.split.final_eval_done is False  # the held-out split was never read
    assert all(o.output_id for o in r.outputs.values())


def test_tools_ran_on_train_rows_only(results):
    r = results["messy_retail"]
    sp = r.state.dataset.split
    assert r.outputs["duplicates"].n_rows == sp.n_train < sp.n_train + sp.n_test
    assert r.outputs["target_distribution"].n_non_null == sp.n_train


def test_state_on_disk_matches_in_memory_state(results, tmp_path_factory):
    r = results["id_numeric"]
    assert r.state.run_id == "bench-id_numeric" and len(r.state.tool_calls) == 10
    # pytest keeps a "runscurrent" symlink next to "runs0" on Linux/macOS, so glob("runs*") can see one real
    # folder twice. Keep real directories only, and de-duplicate by resolved path (works on Windows too).
    roots = {
        p.resolve() for p in tmp_path_factory.getbasetemp().glob("runs*") if p.is_dir() and not p.is_symlink()
    }
    on_disk = [
        load_state(r.state.run_id, root)
        for root in sorted(roots)
        if (root / r.state.run_id / "state.json").exists()
    ]
    assert len(on_disk) == 1 and on_disk[0] == r.state
