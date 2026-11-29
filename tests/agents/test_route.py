"""route(): a pure function of plan status, dependencies, attempts and budgets. No LLM, no I/O."""

from __future__ import annotations

import pytest

from dsagent.agents.graph import (
    IMPLEMENTED_AGENTS,
    describe_stop,
    next_runnable_step,
    pending_reviews,
    route,
)
from dsagent.core.plan import validate_plan
from dsagent.core.state import Plan, PlanStep, StepKind

K = StepKind
ALL = {"data_auditor", "feature_engineer", "model_builder", "explainer", "critic", "principal"}


@pytest.fixture
def state(small_run):
    """A planned run: profile -> quality -> features -> modeling."""
    small_run.plan = validate_plan(Plan(steps=[PlanStep(id="x", kind=K.modeling, agent="model_builder")]))
    return small_run


def step(state, kind):
    return next(s for s in state.plan.steps if s.kind == kind)


def test_no_plan_routes_to_the_principal(small_run):
    assert route(small_run) == "principal_plan"


def test_first_pending_step_with_met_dependencies_goes_to_its_agent(state):
    assert route(state) == "data_auditor"
    assert next_runnable_step(state).kind == K.profile


def test_dependencies_gate_steps(state):
    step(state, K.profile).status = "running"  # quality depends on profile, which is not done
    assert next_runnable_step(state) is None and route(state) == "stop"
    step(state, K.profile).status = "done"
    assert next_runnable_step(state).kind == K.quality


def test_review_comes_before_the_next_step(state):
    step(state, K.profile).status = "done"
    step(state, K.quality).status = "done"
    assert [s.kind for s in pending_reviews(state)] == [K.quality]
    assert route(state) == "principal_review"
    state.reviewed_steps.append(step(state, K.quality).id)
    assert pending_reviews(state) == []
    assert route(state) == "feature_engineer"  # the next pending step goes to its owner
    # an agent that does not exist in this graph means: stop, don't guess
    assert route(state, implemented={"data_auditor"}) == "stop"
    assert "feature_engineer" in describe_stop(state, {"data_auditor"})
    assert "not implemented" in describe_stop(state, {"data_auditor"})


FULL = [
    K.profile,
    K.quality,
    K.features,
    K.modeling,
    K.tuning,
    K.explain,
    K.critique,
    K.final_evaluation,
    K.report,
]


@pytest.fixture
def full(small_run):
    small_run.plan = validate_plan(
        Plan(steps=[PlanStep(id=f"x{i}", kind=k, agent="") for i, k in enumerate(FULL)])
    )
    small_run.reviewed_steps.append(step(small_run, K.quality).id)
    return small_run


def finish(state, *kinds):
    for k in kinds:
        step(state, k).status = "done"


def test_every_step_kind_routes_to_its_owner_in_pipeline_order(full):
    expected = [
        (K.profile, "data_auditor"),
        (K.quality, "data_auditor"),
        (K.features, "feature_engineer"),
        (K.modeling, "model_builder"),
        (K.tuning, "model_builder"),  # modeling and tuning are both the Model Builder's
        (K.explain, "explainer"),
        (K.critique, "critic"),
    ]
    for kind, node in expected:
        assert route(full) in (node, "principal_review"), kind
        if route(full) == "principal_review":
            full.reviewed_steps.append(step(full, K.quality).id)
        assert route(full) == node and next_runnable_step(full).kind == kind
        finish(full, kind)
    full.critic_signoff = True
    assert route(full) == "final_evaluation"
    finish(full, K.final_evaluation)
    assert route(full) == "report"
    finish(full, K.report)
    assert route(full) == "stop" and describe_stop(full) == "all runnable steps are done"


def test_final_evaluation_is_blocked_without_the_critics_signoff(full):
    finish(full, K.profile, K.quality, K.features, K.modeling, K.tuning, K.explain, K.critique)
    full.critic_signoff = False
    assert route(full) == "stop"
    assert "Critic has not signed off" in describe_stop(full)
    full.critic_signoff = True
    assert route(full) == "final_evaluation"


def test_a_reopened_step_sends_the_run_back_and_then_forward_again(full):
    from dsagent.agents.graph import apply_reopen

    finish(full, K.profile, K.quality, K.features, K.modeling, K.tuning, K.explain, K.critique)
    affected = apply_reopen(full, K.modeling, "the baseline was not beaten")
    assert [s.kind for s in affected] == [
        K.modeling,
        K.tuning,
        K.explain,
        K.critique,
        K.final_evaluation,
        K.report,
    ]
    assert step(full, K.modeling).status == "reopened"
    assert [step(full, k).status for k in (K.tuning, K.explain, K.critique)] == ["pending"] * 3
    assert step(full, K.report).status == "pending"
    assert step(full, K.features).status == "done" and full.critic_signoff is False
    assert route(full) == "model_builder" and next_runnable_step(full).kind == K.modeling
    assert [(r.kind, r.reason) for r in full.reopens] == [(K.modeling, "the baseline was not beaten")]
    finish(full, K.modeling, K.tuning, K.explain)
    assert route(full) == "critic"


def test_reopen_chain_is_everything_downstream_and_nothing_else(full):
    from dsagent.core.plan import reopen_chain

    assert [s.kind for s in reopen_chain(full.plan, K.features)][:3] == [K.features, K.modeling, K.tuning]
    assert [s.kind for s in reopen_chain(full.plan, K.explain)] == [
        K.explain,
        K.critique,
        K.final_evaluation,
        K.report,
    ]
    with pytest.raises(ValueError):
        reopen_chain(validate_plan(Plan(steps=[PlanStep(id="a", kind=K.profile, agent="")])), K.modeling)


def test_attempts_are_capped(state):
    cap = state.limits.agents.max_attempts_per_step
    s = step(state, K.profile)
    s.attempts = cap - 1
    assert route(state) == "data_auditor"
    s.attempts = cap
    assert next_runnable_step(state) is None and route(state) == "stop"


def test_failed_step_blocks_what_depends_on_it(state):
    step(state, K.profile).status = "failed"
    assert route(state) == "stop" and describe_stop(state).startswith("step failed: s1 (profile)")


def test_reopened_step_runs_again(state):
    step(state, K.profile).status = "done"
    step(state, K.quality).status = "reopened"
    assert next_runnable_step(state).kind == K.quality


def test_done_and_skipped_steps_are_not_rerun(state):
    for s in state.plan.steps:
        s.status = "done"
    state.reviewed_steps.append(step(state, K.quality).id)
    assert next_runnable_step(state) is None and route(state) == "stop"
    assert describe_stop(state) == "all runnable steps are done"


def test_llm_request_budget_stops_the_run(state):
    assert route(state) == "data_auditor"
    state.llm_usage = {"requests": state.limits.agents.max_llm_requests_per_run - 1}
    assert route(state) == "data_auditor"
    state.llm_usage = {"requests": state.limits.agents.max_llm_requests_per_run}
    assert route(state) == "stop" and "LLM request budget" in describe_stop(state)


def test_graph_step_budget_stops_the_run(state):
    state.graph_steps = state.limits.agents.max_graph_steps
    assert route(state) == "stop" and "graph step budget" in describe_stop(state)


def test_budget_is_checked_before_planning(small_run):
    small_run.graph_steps = small_run.limits.agents.max_graph_steps
    assert route(small_run) == "stop"


def test_explicit_stop_reason_wins(state):
    state.stop_reason = "planning failed"
    assert route(state) == "stop" and describe_stop(state) == "planning failed"


def test_unanswered_target_question_blocks_the_run(small_run):
    small_run.plan = Plan(
        steps=[PlanStep(id="a", kind=K.profile, agent="data_auditor")], questions=["Which column?"]
    )
    small_run.dataset.target = "y"  # known target: the question is not blocking
    assert route(small_run) == "data_auditor"
    small_run.dataset.target = None
    assert route(small_run) == "stop" and describe_stop(small_run) == "needs user input: Which column?"


def test_route_is_pure(state):
    before = state.model_dump_json()
    for _ in range(3):
        route(state)
        describe_stop(state)
        next_runnable_step(state)
    assert state.model_dump_json() == before
    assert IMPLEMENTED_AGENTS == ALL
