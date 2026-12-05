"""Failure policies, with failures injected into the fake LLM and into tools. No network, no real LLM.

Each test breaks one thing and checks what the orchestrator did about it: retry, fallback, skip, stop or LLM
profile switch, and that it is recorded in the RunState, the trace and the report.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import pytest

from dsagent.agents.graph import next_runnable_step, run_agents
from dsagent.agents.tracing import read_trace
from dsagent.core.config import OrchestratorConfig
from dsagent.core.outputs import TOOL_REGISTRY, load_output
from dsagent.core.paths import RunPaths
from tests.agents.conftest import make_llm, offered_tools, reply
from tests.agents.fakes import GOAL, PipelineBrain
from tests.agents.test_graph_e2e import go, small_limits


class Flaky:
    """Wraps the pipeline brain: the first ``turns`` turns that want ``submission`` only get chatter."""

    def __init__(self, submission: str, turns: int = 999, delay: float = 0.0) -> None:
        self.brain, self.submission, self.turns, self.delay = PipelineBrain(), submission, turns, delay
        self.seen = 0

    def __call__(self, **kw: Any) -> dict:
        if self.submission in offered_tools(kw):
            first = not any(m["role"] == "assistant" for m in kw["messages"])
            self.seen += first
            if self.seen <= self.turns:
                time.sleep(self.delay)
                return reply(content="let me think about it")
        return self.brain(**kw)


def policies(**steps: dict) -> OrchestratorConfig:
    return OrchestratorConfig.model_validate({"steps": steps})


def break_tool(monkeypatch, name: str, message: str = "boom") -> None:
    def boom(ctx, inp):
        raise RuntimeError(message)

    monkeypatch.setitem(TOOL_REGISTRY, name, dataclasses.replace(TOOL_REGISTRY[name], fn=boom))


def kinds(state, step: str) -> list[str]:
    return [r.kind for r in state.recoveries if r.step == step]


def statuses(state) -> dict[str, str]:
    return {s.kind.value: s.status for s in state.plan.steps}


def report_text(root, run_id) -> str:
    return (RunPaths.for_run(run_id, root).dir / "report.md").read_text(encoding="utf-8")


@pytest.fixture
def run(bench_dir, tmp_path, keys):
    """``run(brain, **kw) -> RunResult`` with the backoff waits collected instead of slept."""
    waits: list[float] = []

    def _run(brain, **kw):
        return go(bench_dir, tmp_path, brain, run_id="o", sleep=waits.append, **kw)

    _run.waits, _run.root = waits, tmp_path
    return _run


# ---- retry ----------------------------------------------------------------------------------------------
def test_a_failed_attempt_is_retried_with_backoff(run):
    res = run(Flaky("submit_features", turns=1))
    s = res.state
    assert statuses(s)["features"] == "done" and s.stop_reason == "all runnable steps are done"
    assert kinds(s, "features") == ["retry"] and run.waits == [2.0]
    assert "attempt 2 of 2" in s.recoveries[0].action and "max_errors" in s.recoveries[0].reason
    events = [e for e in read_trace(RunPaths.for_run("o", run.root).trace_jsonl) if e["type"] == "recovery"]
    assert [e["recovery"] for e in events] == ["retry"]
    text = report_text(run.root, "o")
    assert "## What went wrong and how it was handled" in text and "| Retry |" in text


def test_a_clean_run_says_nothing_went_wrong(run):
    res = run(PipelineBrain())
    assert res.state.recoveries == []
    assert "Nothing needed handling" in report_text(run.root, "o")


# ---- fall back ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("submission", "step"),
    [("submit_audit", "profile"), ("submit_features", "features"), ("submit_critique", "critique")],
)
def test_an_agent_that_uses_up_its_attempts_is_replaced_by_the_autopilot_recipe(run, submission, step):
    res = run(Flaky(submission, turns=2 if step == "profile" else 999))
    s = res.state
    assert statuses(s)[step] == "done" and s.dataset.split.final_eval_done
    assert kinds(s, step) == ["retry", "fallback"]
    assert "autopilot recipe" in next(r for r in s.recoveries if r.kind == "fallback").action
    assert any(w.code == "STEP_FALLBACK" for w in s.warnings)
    assert "autopilot recipe" in report_text(run.root, "o")


def test_if_the_feature_recipe_fails_too_the_baseline_features_are_used(run, monkeypatch):
    import dsagent.agents.autopilot as A

    def broken(run_):
        raise RuntimeError("recipe bug")

    monkeypatch.setitem(A.WRITERS, "submit_features", broken)
    s = run(Flaky("submit_features")).state
    falls = [(r.action, r.ok) for r in s.recoveries if r.kind == "fallback"]
    assert falls[0][1] is False and "recipe bug" in falls[0][0]
    assert falls[1] == ("used the plain baseline feature set", True)
    assert s.dataset.split.final_eval_done and any(w.code == "FEATURE_FALLBACK_BASELINE" for w in s.warnings)


def test_if_optuna_fails_the_untuned_best_model_is_kept(run, monkeypatch):
    break_tool(monkeypatch, "optuna_search", "optuna crashed")
    s = run(PipelineBrain()).state
    assert statuses(s)["tuning"] == "done" and s.dataset.split.final_eval_done
    last = [r for r in s.recoveries if r.step == "tuning"][-1]
    assert last.action == "kept the best untuned model from the comparison" and last.ok
    assert "optuna crashed" in last.reason
    assert next(e for e in s.experiments if e.selected).params == {} or all(
        r.tool != "optuna_search" or not r.ok for r in s.tool_calls
    )
    assert "kept the best untuned model" in report_text(run.root, "o")


def test_if_shap_fails_permutation_importance_explains_the_model(run, monkeypatch):
    break_tool(monkeypatch, "shap_global", "shap crashed")
    s = run(PipelineBrain()).state
    assert statuses(s)["explain"] == "done" and s.dataset.split.final_eval_done
    assert any(r.tool == "permutation_importance" and r.ok for r in s.tool_calls)
    assert any("permutation importance" in r.action and r.ok for r in s.recoveries)
    assert "What drives the predictions (permutation importance)" in report_text(run.root, "o")


def test_a_failed_report_text_falls_back_to_the_template(run):
    s = run(Flaky("submit_report_text")).state
    assert statuses(s)["report"] == "done" and kinds(s, "report") == ["fallback"]
    assert any(w.code == "REPORT_TEXT_FALLBACK" for w in s.warnings)
    assert "fixed template" in report_text(run.root, "o")


# ---- LLM provider failure ---------------------------------------------------------------------------------
class ProviderDown:
    """The primary profile's calls fail; with ``everything`` all providers do."""

    def __init__(self, everything: bool = False) -> None:
        self.brain, self.everything, self.primary = PipelineBrain(), everything, None

    def __call__(self, **kw: Any) -> dict:
        self.primary = self.primary or kw["model"]
        if self.everything or kw["model"] == self.primary:
            raise RuntimeError("401 invalid api key")
        return self.brain(**kw)


def test_a_failing_llm_provider_switches_profile_and_says_so(run):
    s = run(ProviderDown()).state
    assert s.dataset.split.final_eval_done
    switches = [r for r in s.recoveries if r.kind == "profile_switch"]
    assert switches and "from 'dev' to 'backup'" in switches[0].action
    assert "LLM profile switch" in report_text(run.root, "o")


def test_with_every_provider_down_the_autopilot_recipes_finish_the_run(run):
    s = run(ProviderDown(everything=True), target="churned").state
    assert s.dataset.split.final_eval_done, s.stop_reason
    assert {r.step for r in s.recoveries if r.kind == "fallback"} >= {
        "plan",
        "features",
        "modeling",
        "critique",
    }


def test_with_every_provider_down_and_no_target_the_run_asks_instead_of_guessing(run):
    s = run(ProviderDown(everything=True)).state
    assert s.stop_reason.startswith("needs user input") and s.dataset.split is None


def test_the_stop_policy_for_a_provider_failure_stops_with_the_reason(run):
    cfg = OrchestratorConfig.model_validate({"llm": {"on_provider_failure": "stop"}})
    s = run(ProviderDown(everything=True), orchestrator=cfg).state
    assert s.plan is None and s.stop_reason.startswith("The LLM provider failed and the policy is to stop")
    assert [r.kind for r in s.recoveries] == ["stop"] and run.waits == []


# ---- skip -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("submission", "step"), [("submit_tuning", "tuning"), ("submit_explanation", "explain")]
)
def test_a_skippable_step_is_skipped_with_a_warning_and_the_run_goes_on(run, submission, step):
    s = run(Flaky(submission), orchestrator=policies(**{step: {"fallbacks": []}})).state
    assert statuses(s)[step] == "skipped" and statuses(s)["report"] == "done", s.stop_reason
    assert kinds(s, step) == ["retry", "skip"]
    assert any(w.code == "STEP_SKIPPED" for w in s.warnings)
    assert "| Skipped |" in report_text(run.root, "o")


def test_a_skipped_step_satisfies_the_steps_that_depend_on_it(run):
    s = run(PipelineBrain()).state
    for step in s.plan.steps:
        step.status = "pending"
    s.plan.steps[0].status = "skipped"
    assert next_runnable_step(s).id == s.plan.steps[1].id


# ---- stop -------------------------------------------------------------------------------------------------
def test_when_nothing_works_the_run_stops_with_a_clear_reason(run, monkeypatch):
    break_tool(monkeypatch, "train_cv", "training is broken")
    s = run(PipelineBrain()).state
    assert statuses(s)["modeling"] == "failed" and not s.dataset.split.final_eval_done
    assert s.stop_reason.startswith("step failed: ") and "training is broken" in s.stop_reason
    assert kinds(s, "modeling") == ["retry", "fallback", "stop"]
    assert not any(r.tool == "final_holdout_evaluation" for r in s.tool_calls)
    doc = (RunPaths.for_run("o", run.root).dir / "model_validation.md").read_text(encoding="utf-8")
    assert "did not reach its final result" in doc and "training is broken" in doc


def test_the_final_evaluation_is_never_retried(run, monkeypatch):
    break_tool(monkeypatch, "final_holdout_evaluation", "disk error")
    s = run(PipelineBrain()).state
    assert s.stop_reason == "The final evaluation failed: RuntimeError: disk error"
    assert kinds(s, "final_evaluation") == ["stop"]
    assert next(p for p in s.plan.steps if p.kind.value == "final_evaluation").attempts == 1


def test_an_unmet_precondition_stops_before_the_step_runs(run):
    s = run(PipelineBrain(), orchestrator=policies(features={"preconditions": ["critic_signoff"]})).state
    assert "needs that the Critic has signed off" in s.stop_reason
    assert not any(r.agent == "feature_engineer" for r in s.tool_calls)


def test_a_step_over_its_time_limit_is_cut_off_and_handled(run):
    cfg = policies(review={"timeout_s": 0.2, "max_attempts": 1})
    s = run(Flaky("submit_review", delay=0.4), orchestrator=cfg).state
    first = next(r for r in s.recoveries if r.step == "review")
    assert first.kind == "fallback" and first.reason.startswith("timeout")
    assert s.dataset.split.final_eval_done


# ---- playbooks in a run -----------------------------------------------------------------------------------
def test_matching_playbooks_reach_the_right_agents_and_are_recorded(bench_dir, tmp_path, keys):
    brain = PipelineBrain()
    res = run_agents(
        bench_dir / "leaky_churn.csv",
        GOAL + " for an insurance company",
        llm=make_llm(brain, "p"),
        runs_root=tmp_path,
        run_id="p",
        limits=small_limits(),
    )
    s = res.state
    fired = {p.name for p in s.playbooks}
    assert "fairness_sensitive_domain" in fired and "imbalanced_data" not in fired
    got = {p.agent for p in s.playbooks if p.name == "fairness_sensitive_domain"}
    assert {"principal", "data_auditor", "explainer", "critic"} == got
    assert all(p.injected and p.reasons == ['the goal mentions "insurance"'] for p in s.playbooks)
    with_text = [
        kw for kw in brain.requests if "### fairness_sensitive_domain" in kw["messages"][1]["content"]
    ]
    speakers = {n for kw in with_text for n in offered_tools(kw) if n.startswith("submit_")}
    assert "submit_audit" in speakers and "submit_features" not in speakers
    events = [e for e in read_trace(RunPaths.for_run("p", tmp_path).trace_jsonl) if e["type"] == "playbook"]
    assert len(events) == len(s.playbooks)
    for tool in ("high_cardinality", "target_distribution"):
        rec = next(r for r in s.tool_calls if r.tool == tool and r.agent == "orchestrator")
        assert load_output(RunPaths.for_run("p", tmp_path), rec.output_id)["output"]


def test_a_bad_playbook_stops_the_run_before_anything_is_created(bench_dir, tmp_path, keys, monkeypatch):
    import shutil

    from dsagent.core import playbooks as P

    folder = tmp_path / "books"
    shutil.copytree(P.DEFAULT_PLAYBOOKS_DIR, folder)
    (folder / "situations" / "broken.md").write_text("no front matter", encoding="utf-8")
    monkeypatch.setenv("DSAGENT_PLAYBOOKS_DIR", str(folder))
    with pytest.raises(P.PlaybookError, match="broken.md"):
        go(bench_dir, tmp_path / "runs", PipelineBrain())
    assert not (tmp_path / "runs").exists()
