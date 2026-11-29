"""User-stated targets: the recall-goal contradiction (Phase 5c bug) and the Critic's goal check.

The bug: on a finished leaky_churn run with "Keep recall above 70%", the dashboard's threshold analysis said the
target was met at threshold 0.32, while the Model Builder, Feature Engineer and Critic all wrote that the recall
target was "not verified", because threshold_analysis only ran AFTER the Model Builder's turn and no agent saw it.
"""

from __future__ import annotations

import re

import pytest

from dsagent.agents.common import call_tool, load_tool_output, missing_check_problems
from dsagent.agents.model_builder import MODEL_SPEC
from dsagent.core.state import EvidenceRef, Finding, GoalTarget
from dsagent.tools.critique import MethodologyChecklistInput, goal_target_status, methodology_checklist
from tests.agents.fakes import GOAL, PipelineBrain
from tests.agents.test_critic import build

RECALL_GOAL = GOAL + " and tell me what drives it. Keep recall above 70%."
CLAIM = re.compile(r"not (?:been )?(?:verified|checked|covered)|unverified|unchecked", re.IGNORECASE)


# ---- the claim guard ------------------------------------------------------------------------------------------
def test_missing_check_claims_are_rejected_on_a_binary_task(small_run):
    assert small_run.dataset.task_type == "binary"
    bad = [
        "The recall target was not checked by these tools.",
        "Recall floor has not been verified for the selected model.",
        "The user's recall requirement is not covered by any checklist.",
        "Calibration is unverified.",
    ]
    for text in bad:
        assert missing_check_problems(text, "finding 1", small_run), text
    fine = [
        "The recall target is not met at any threshold.",  # an honest unmet result is not a "missing check"
        "There are no missing values above any threshold.",
        "Tenure is the strongest driver; the score was checked on the selected model.",
    ]
    for text in fine:
        assert not missing_check_problems(text, "finding 1", small_run), text


def test_missing_check_message_points_at_the_existing_output(small_run, runs_root):
    ctx = build(small_run, runs_root)
    ref = next(e.ref for e in small_run.experiments if e.selected)
    out = call_tool(ctx, MODEL_SPEC, "threshold_analysis", cv_ref=ref, target_recall=0.7)
    (msg,) = missing_check_problems("Recall target not verified.", "finding 2", small_run)
    assert out.output_id in msg and "cite it instead" in msg


def test_a_regression_run_may_say_recall_is_not_checked(small_run):
    small_run.dataset.task_type = "regression"
    assert not missing_check_problems("Recall was not checked.", "finding 1", small_run)


# ---- the Critic's goal check (deterministic, from tool outputs) ----------------------------------------------
@pytest.fixture
def targeted(small_run, runs_root):
    ctx = build(small_run, runs_root)
    ctx.agent = "model_builder"
    small_run.goal.constraints = [GoalTarget(metric="recall", min_value=0.7, text="recall above 70%")]
    return small_run, ctx, next(e.ref for e in small_run.experiments if e.selected)


def _goal_check(ctx):
    mc = methodology_checklist(ctx, MethodologyChecklistInput())
    return next(c for c in mc.checks if c.id == "goal_targets_met")


def test_goal_check_fails_critically_when_no_threshold_analysis_exists(targeted):
    state, ctx, _ = targeted
    chk = _goal_check(ctx)
    assert chk.critical and not chk.passed and "not checked" in chk.detail


def test_goal_check_passes_when_the_target_is_met(targeted, runs_root):
    state, ctx, ref = targeted
    out = call_tool(ctx, MODEL_SPEC, "threshold_analysis", cv_ref=ref, target_recall=0.7)
    assert out.target_met is True
    (row,) = goal_target_status(state, ctx.paths)
    assert row.status == "met" and row.output_id == out.output_id
    assert row.text == (
        f"Recall ≥ 70%: met at threshold {out.recommended.threshold:.2f} (precision {out.recommended.precision:.0%})"
    )
    chk = _goal_check(ctx)
    assert chk.passed and chk.critical and row.text in chk.detail


def test_an_unmet_target_must_be_reported_in_a_finding(targeted):
    state, ctx, ref = targeted
    # (a precision target is nearly always reachable at a high threshold; an F1 of 0.99 is not, on noisy data)
    state.goal.constraints = [GoalTarget(metric="f1", min_value=0.99, text="F1 of 0.99")]
    out = call_tool(ctx, MODEL_SPEC, "threshold_analysis", cv_ref=ref, target_f1=0.99)
    assert out.target_met is False and out.target_kind == "f1"
    chk = _goal_check(ctx)
    assert not chk.passed and chk.critical and "NOT reported" in chk.detail
    state.findings.append(
        Finding(
            id="F9", agent="model_builder", category="model", severity="medium",
            title="F1 target not met",
            detail="No threshold reaches it: {{ref:%s.recommended.f1|round2}} at best." % out.output_id,
            evidence=[EvidenceRef(output_id=out.output_id, field="target_met")],
        )
    )  # fmt: skip
    chk = _goal_check(ctx)
    assert chk.passed and "reported in F9" in chk.detail


def test_a_goal_without_targets_adds_no_goal_check(small_run, runs_root):
    ctx = build(small_run, runs_root)
    assert not small_run.goal.targets()
    assert all(c.id != "goal_targets_met" for c in methodology_checklist(ctx, MethodologyChecklistInput()).checks)


# ---- the contradiction, end to end with the fake LLM ---------------------------------------------------------
@pytest.fixture(scope="module")
def contradiction_run(bench_dir, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("GROQ_API_KEY", "x")
    mp.setenv("GEMINI_API_KEY", "x")
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    root = tmp_path_factory.mktemp("goal")
    from dsagent.agents.graph import run_agents
    from tests.agents.conftest import make_llm
    from tests.agents.test_graph_e2e import small_limits

    brain = PipelineBrain(contradict=True)  # first tries claim the recall target was "not verified"
    res = run_agents(
        bench_dir / "leaky_churn.csv", RECALL_GOAL, llm=make_llm(brain, "goal"), runs_root=root, run_id="goal",
        limits=small_limits(),
    )  # fmt: skip
    yield res, brain, root
    mp.undo()


def test_the_goal_target_is_parsed_into_constraints(contradiction_run):
    res, *_ = contradiction_run
    assert [(t.metric, t.min_value) for t in res.state.goal.targets()] == [("recall", 0.7)]


def test_every_not_verified_claim_was_sent_back_naming_the_tool(contradiction_run):
    res, brain, _ = contradiction_run
    rejections = [
        m["content"]
        for kw in brain.requests
        for m in kw["messages"]
        if m["role"] == "tool" and "was rejected" in m["content"] and "says a check is missing" in m["content"]
    ]
    rejected_submits = {re.search(r"(submit_\w+) was rejected", r).group(1) for r in rejections}
    # Feature Engineer (before modeling), Model Builder (output exists) and Critic all had the claim refused
    assert {"submit_features", "submit_tuning", "submit_critique"} <= rejected_submits
    assert any("threshold_analysis-" in r and "cite it instead" in r for r in rejections)
    assert any("runs automatically on the selected model" in r for r in rejections)  # FE: not run yet


def test_no_recorded_finding_contradicts_the_tool_output(contradiction_run):
    res, *_ = contradiction_run
    s = res.state
    assert s.stop_reason == "all runnable steps are done" and s.critic_signoff
    claims = [f.title for f in s.findings if CLAIM.search(f"{f.title} {f.detail}")]
    assert claims == []


def test_model_builder_cites_threshold_and_calibration_on_the_selected_model(contradiction_run):
    res, _, root = contradiction_run
    s = res.state
    sel = next(e for e in s.experiments if e.selected)
    from dsagent.core.context import ToolContext

    ctx = ToolContext.from_run(s, root)
    thr = [r.output_id for r in s.tool_calls if r.tool == "threshold_analysis" and r.agent == "model_builder"]
    cal = [r.output_id for r in s.tool_calls if r.tool == "calibration_check" and r.agent == "model_builder"]
    assert thr and cal
    out = load_tool_output(ctx, thr[-1])
    assert (out["cv_ref"], out["target_kind"], out["target_value"]) == (sel.ref, "recall", 0.7)
    cited = {ev.output_id for f in s.findings if f.agent == "model_builder" for ev in f.evidence}
    assert thr[-1] in cited and cal[-1] in cited
    # the threshold ran BEFORE the Model Builder's last submission, so its turn could see it
    idx = {r.output_id: i for i, r in enumerate(s.tool_calls)}
    assert idx[thr[-1]] < max(i for i, r in enumerate(s.tool_calls) if r.tool == "overfit_gap") + 3


def test_critic_goal_check_passes_and_the_critic_reports_it(contradiction_run):
    res, _, root = contradiction_run
    s = res.state
    from dsagent.core.context import ToolContext

    ctx = ToolContext.from_run(s, root)
    mc_id = [r.output_id for r in s.tool_calls if r.tool == "methodology_checklist"][-1]
    chk = next(c for c in load_tool_output(ctx, mc_id)["checks"] if c["id"] == "goal_targets_met")
    assert chk["passed"] and chk["critical"]
    assert any(
        ev.output_id == mc_id and "goal_targets_met" in ev.field
        for f in s.findings
        if f.agent == "critic"
        for ev in f.evidence
    )
    (row,) = goal_target_status(s, ctx.paths)
    assert row.status == "met" and row.text.startswith("Recall ≥ 70%: met at threshold ")
