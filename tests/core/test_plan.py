"""validate_plan: fixes prerequisites, orders steps, rejects illegal ones. Deterministic, no LLM."""

from __future__ import annotations

import pytest

from dsagent.core.plan import STEP_OWNER, PlanError, validate_plan
from dsagent.core.state import Plan, PlanStep, StepKind

K = StepKind


def plan_of(*kinds: StepKind, agent: bool = False, **kw) -> Plan:
    return Plan(
        steps=[
            PlanStep(id=f"d{i}", kind=k, agent=STEP_OWNER[k] if agent else "", **kw)
            for i, k in enumerate(kinds)
        ]
    )


def kinds(p: Plan) -> list[StepKind]:
    return [s.kind for s in p.steps]


def test_missing_prerequisites_are_added_transitively_in_order():
    fixed = validate_plan(plan_of(K.modeling))
    assert kinds(fixed) == [K.profile, K.quality, K.features, K.modeling]
    assert [s.id for s in fixed.steps] == ["s1", "s2", "s3", "s4"]
    assert [s.agent for s in fixed.steps] == [
        "data_auditor",
        "data_auditor",
        "feature_engineer",
        "model_builder",
    ]
    assert fixed.steps[3].depends_on == ["s3"] and fixed.steps[0].depends_on == []
    assert sum("Added missing prerequisite" in n for n in fixed.notes) == 3  # profile, quality, features


def test_report_pulls_in_the_whole_chain():
    fixed = validate_plan(plan_of(K.report))
    assert kinds(fixed) == [
        K.profile,
        K.quality,
        K.features,
        K.modeling,
        K.critique,
        K.final_evaluation,
        K.report,
    ]


def test_steps_are_reordered_and_dependencies_rebuilt():
    prediction = [k for k in K if k is not K.cluster]  # clustering has its own chain
    full = plan_of(*reversed(prediction))  # every kind, in reverse order
    fixed = validate_plan(full)
    assert kinds(fixed) == prediction
    by = {s.kind: s for s in fixed.steps}
    assert by[K.explain].depends_on == [
        by[K.modeling].id,
        by[K.tuning].id,
    ]  # tuning precedes explain when present
    assert by[K.critique].depends_on == [by[K.modeling].id, by[K.explain].id, by[K.tuning].id]
    assert by[K.final_evaluation].depends_on == [by[K.critique].id]
    assert not fixed.notes  # nothing had to be added


def test_optional_steps_are_not_invented():
    fixed = validate_plan(plan_of(K.profile, K.quality))
    assert kinds(fixed) == [K.profile, K.quality] and not fixed.notes
    assert kinds(validate_plan(plan_of(K.modeling, K.explain)))[-2:] == [
        K.modeling,
        K.explain,
    ]  # no tuning added


def test_duplicate_kinds_are_dropped_with_a_note_and_validation_is_idempotent():
    fixed = validate_plan(plan_of(K.profile, K.profile, K.quality))
    assert kinds(fixed) == [K.profile, K.quality]
    assert any("duplicate" in n.lower() for n in fixed.notes)
    assert validate_plan(fixed) == fixed


def test_rationale_and_questions_survive():
    p = plan_of(K.profile, rationale="look first")
    p.questions = ["Which column?"]
    fixed = validate_plan(p)
    assert fixed.steps[0].rationale == "look first" and fixed.questions == ["Which column?"]


def test_illegal_steps_are_rejected():
    with pytest.raises(PlanError, match="no steps"):
        validate_plan(Plan(steps=[]))
    with pytest.raises(PlanError, match="unknown agent"):
        validate_plan(
            Plan(steps=[PlanStep(id="a", kind=K.profile, agent="reporter")])
        )  # no separate Reporter
    with pytest.raises(PlanError, match="belongs to 'data_auditor'"):
        validate_plan(Plan(steps=[PlanStep(id="a", kind=K.profile, agent="critic")]))
    with pytest.raises(PlanError, match="unknown step"):
        validate_plan(
            Plan(steps=[PlanStep(id="a", kind=K.profile, agent="data_auditor", depends_on=["zzz"])])
        )
    with pytest.raises(PlanError) as ei:
        validate_plan(
            Plan(
                steps=[
                    PlanStep(id="a", kind=K.profile, agent="critic"),
                    PlanStep(id="b", kind=K.quality, agent="nobody"),
                ]
            )
        )
    assert len(ei.value.problems) == 2  # every problem is reported at once


def test_closed_vocabulary_is_enforced_by_the_model():
    with pytest.raises(ValueError):
        PlanStep(id="a", kind="hyperparameter_voodoo", agent="model_builder")  # type: ignore[arg-type]
