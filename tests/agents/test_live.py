"""Live tests: the REAL LLM, profile ``claude_dev`` (Claude Haiku for every agent). Excluded by default; run with
``uv run pytest -m live -s``.

They need ``ANTHROPIC_API_KEY`` (loaded from ``.env`` by python-dotenv; the value is never printed), cost a few
cents each and take a few minutes. The response cache is OFF so tokens, time and cost are real. A skipped test
means the key is not set. Reports are written under ``runs/`` so you can open them.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import pytest
from dotenv import load_dotenv

from dsagent.agents.graph import run_agents
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefResolver, find_bare_numbers
from dsagent.tools.critique import names_for_run
from dsagent.tools.features import FeatureSpec, spec_input_columns

pytestmark = pytest.mark.live

PROFILE = "claude_dev"
RUNS = Path("runs")
MAX_TOKENS = 100_000  # the goal is ~60k; this only catches a runaway


@pytest.fixture(scope="module", autouse=True)
def _env():
    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY is not set")


def run_full(bench_dir, name: str, goal: str, **kw):
    run_id = f"live-{name}-{uuid.uuid4().hex[:4]}"
    res = run_agents(
        bench_dir / f"{name}.csv",
        goal,
        profile=PROFILE,
        runs_root=RUNS,
        run_id=run_id,
        enable_cache=False,
        **kw,
    )
    s, u = res.state, res.llm.usage
    print(
        f"\n[{name}] run {run_id}: {u.requests} requests, {u.total_tokens} tokens, ${u.cost_usd:.4f}, "
        f"{res.seconds:.0f}s, stop: {s.stop_reason}\n  report: {(RunPaths.for_run(run_id, RUNS).dir / 'report.html').resolve()}"
    )
    for role, b in u.by_role.items():
        print(f"    {role:<17}{int(b['requests']):>3} req {int(b['tokens']):>7} tokens ${b['cost_usd']:.4f}")
    return res


def check_report_and_prose(res) -> str:
    s = res.state
    paths = RunPaths.for_run(s.run_id, RUNS)
    resolver = RefResolver(paths, s)
    names = names_for_run(s, paths)
    for f in s.findings:  # every placeholder resolves to a real tool number, and no bare numbers
        for text in (f.title, f.detail):
            resolver.resolve(text)
            assert find_bare_numbers(text, names) == [], (f.id, text)
    for d in s.decisions:
        resolver.resolve(d.rationale)
    html = (paths.dir / "report.html").read_text(encoding="utf-8")
    md = (paths.dir / "report.md").read_text(encoding="utf-8")
    assert "{{ref" not in html and "{{ref" not in md
    for heading in ("Executive summary", "Model comparison", "Tuning recommendations", "Critic review"):
        assert heading in md
    return md


def check_pipeline_outcome(res):
    s = res.state
    assert s.stop_reason == "all runnable steps are done", s.stop_reason
    assert s.critic_signoff is True
    assert [x.status for x in s.plan.steps] == ["done"] * len(s.plan.steps)
    assert s.dataset.split.final_eval_done is True
    assert [r.tool for r in s.tool_calls].count("final_holdout_evaluation") == 1
    assert len(s.reopens) <= s.limits.agents.max_reopens
    assert (
        res.llm.usage.total_tokens < MAX_TOKENS
        and res.llm.usage.requests <= s.limits.agents.max_llm_requests_per_run
    )
    # nothing excluded by the Principal was ever read by the final feature spec
    spec = FeatureSpec.model_validate(s.feature_spec)
    reads = set(spec_input_columns(spec, list(s.dataset.columns), s.dataset.target))
    assert reads.isdisjoint(s.excluded_columns())


def test_leaky_churn_full_run_excludes_the_leak_signs_off_and_writes_the_report(bench_dir):
    res = run_full(bench_dir, "leaky_churn", "predict which customers will churn")
    s = res.state
    assert s.dataset.target == "churned"
    check_pipeline_outcome(res)
    assert "churn_risk_score" in s.excluded_columns()
    crit = [f for f in s.findings if f.severity == "critical" and "churn_risk_score" in f.columns]
    assert crit and any(f.category == "leakage" for f in crit)
    md = check_report_and_prose(res)
    assert "churn_risk_score" in md
    assert re.search(r"Held-out test roc_auc \| 0\.\d+", md) or "Held-out test" in md


def test_clean_housing_full_run_signs_off_and_writes_the_report(bench_dir):
    res = run_full(bench_dir, "clean_housing", "predict house prices")
    s = res.state
    assert s.dataset.target == "price" and s.dataset.task_type == "regression"
    check_pipeline_outcome(res)
    check_report_and_prose(res)
