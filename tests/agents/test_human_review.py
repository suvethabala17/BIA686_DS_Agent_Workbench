"""Human in the loop (Phase 6): a "review decisions" run pauses after the Principal's review (LangGraph
``interrupt``), the pause is checkpointed to SQLite, and the run resumes with a person's answers, here from a
fresh adapter and a fresh fake brain, as after a server restart. Fake LLM, no network."""

from __future__ import annotations

import pytest

from dsagent.agents.graph import CHECKPOINT_FILE, resume_agents, run_agents
from dsagent.agents.tracing import read_trace
from dsagent.core.paths import RunPaths
from dsagent.core.state import load_state
from tests.agents.conftest import make_llm
from tests.agents.fakes import GOAL, LEAK, PipelineBrain
from tests.agents.test_graph_e2e import small_limits


@pytest.fixture(scope="module")
def paused(bench_dir, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("GROQ_API_KEY", "x")
    mp.setenv("GEMINI_API_KEY", "x")
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    root = tmp_path_factory.mktemp("hitl")
    res = run_agents(
        bench_dir / "leaky_churn.csv", GOAL, llm=make_llm(PipelineBrain(), "hitl"), runs_root=root,
        run_id="hitl", limits=small_limits(), review_decisions=True,
    )  # fmt: skip
    yield res, root
    mp.undo()


def test_the_run_pauses_after_the_principal_review_with_a_durable_checkpoint(paused):
    res, root = paused
    assert res.paused and res.state.stop_reason is None
    assert (RunPaths.for_run("hitl", root).dir / CHECKPOINT_FILE).exists()
    disk = load_state("hitl", root)
    assert disk.human_review is not None and disk.human_review.status == "pending"
    assert disk.feature_spec is None and not disk.experiments  # nothing was modeled before the review
    nodes = [e["node"] for e in read_trace(RunPaths.for_run("hitl", root).trace_jsonl) if e["type"] == "node"]
    assert nodes[-2:] == ["principal_review", "human_review"]
    kinds = {i["kind"] for i in res.review["items"]}
    assert "policy_exclusion" in kinds
    pol = next(i for i in res.review["items"] if i["kind"] == "policy_exclusion" and i["column"] == LEAK)
    assert pol["reason_required"]


def test_resume_after_restart_applies_the_override_and_finishes(paused):
    res, root = paused
    pol = next(i for i in res.review["items"] if i["kind"] == "policy_exclusion" and i["column"] == LEAK)
    answer = {
        "actions": [
            {"decision_id": pol["decision_id"], "action": "override",
             "reason": "The owner confirmed this score exists 30 days before churn."},
        ]
    }  # fmt: skip
    usage_before = load_state("hitl", root).llm_usage["requests"]
    # a NEW adapter and a NEW brain: nothing from the first process survives except the files on disk
    done = resume_agents("hitl", answer, runs_root=root, llm=make_llm(PipelineBrain(), "hitl"))
    s = done.state
    assert not done.paused and s.stop_reason == "all runnable steps are done"
    assert s.human_review.status == "approved"
    user = [d for d in s.decisions if d.agent == "user"]
    assert [(d.action, d.column) for d in user] == [("override_keep", LEAK)]
    assert LEAK not in s.excluded_columns() and LEAK in s.overridden_columns()
    assert s.llm_usage["requests"] > usage_before  # accounting continued from before the pause
    paths = RunPaths.for_run("hitl", root)
    md = (paths.dir / "report.md").read_text(encoding="utf-8")
    assert "HUMAN OVERRIDE of the leakage policy" in md and "30 days before churn" in md
    html = (paths.dir / "report.html").read_text(encoding="utf-8")
    assert 'class="alert"' in html
    assert (paths.dir / "model" / "model_card.json").exists()


def test_a_finished_run_cannot_be_resumed_again(paused):
    _, root = paused
    with pytest.raises(ValueError, match="not paused"):
        resume_agents("hitl", {"actions": []}, runs_root=root, llm=make_llm(PipelineBrain(), "hitl"))
