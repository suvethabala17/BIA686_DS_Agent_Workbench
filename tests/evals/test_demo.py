from __future__ import annotations

import json
import re

from dsagent.core.state import load_state
from dsagent.evals.demo import run_demo


def test_demo_writes_self_contained_html_with_findings_and_charts(bench_dir, tmp_path):
    res = run_demo("leaky_churn", data_dir=bench_dir, runs_root=tmp_path / "runs")
    assert res.html_path == tmp_path / "runs" / "demo" / "phase1a.html" and res.html_path.exists()
    page = res.html_path.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "<title>Phase 1A demo - leaky_churn</title>" in page
    assert 'src="http' not in page and "<script src" not in page  # offline: Plotly.js is inlined
    assert page.count("Plotly.newPlot(") == res.n_charts >= 4
    for needle in (
        "profile_dataset",
        "single_feature_leakage_screen",
        "churn_risk_score",
        "CRITICAL",
        "caught",
    ):
        assert needle in page, needle
    assert "MISSED" not in page
    assert all(d.caught for d in res.detections)


def test_demo_chart_payloads_are_valid_json(bench_dir, tmp_path):
    res = run_demo("messy_retail", data_dir=bench_dir, runs_root=tmp_path / "runs")
    page = res.html_path.read_text(encoding="utf-8")
    payloads = re.findall(r"var f\d+=(\{.*?\});Plotly\.newPlot", page)
    assert len(payloads) == res.n_charts
    for p in payloads:
        fig = json.loads(p)
        # an annotation-only figure is the legitimate "no missing values" chart
        assert fig["data"] or fig["layout"]["annotations"]


def test_demo_persists_run_and_leaves_test_split_untouched(bench_dir, tmp_path):
    res = run_demo("temporal_default", data_dir=bench_dir, runs_root=tmp_path / "runs")
    state = load_state("demo", tmp_path / "runs")
    assert state.dataset.split.strategy == "time" and state.dataset.split.final_eval_done is False
    outs = list((tmp_path / "runs" / "demo" / "outputs").glob("*.json"))
    assert len(outs) == len(state.tool_calls) == len(res.state.tool_calls) > 15


def test_demo_on_the_control_reports_no_critical_flags(bench_dir, tmp_path):
    res = run_demo("clean_housing", data_dir=bench_dir, runs_root=tmp_path / "runs")
    page = res.html_path.read_text(encoding="utf-8")
    assert "Control dataset" in page and "no critical flags" in page
    assert "badge sev-critical" not in page


def test_demo_is_rerunnable(bench_dir, tmp_path):
    run_demo("id_numeric", data_dir=bench_dir, runs_root=tmp_path / "runs")
    res = run_demo(
        "id_numeric", data_dir=bench_dir, runs_root=tmp_path / "runs"
    )  # second run replaces the first
    assert len(list((tmp_path / "runs" / "demo" / "outputs").glob("*.json"))) == len(res.state.tool_calls)
