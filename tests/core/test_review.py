"""core.review: what a person may approve / override after the Principal's review (Phase 6). Pure, no LLM."""

from __future__ import annotations

import pytest

from dsagent.core.review import ReviewError, apply_review, needs_review, review_payload, validate_actions
from dsagent.core.state import Decision, ReviewAction


@pytest.fixture
def state(small_run):
    return _prep(small_run)


def _prep(s):
    s.review_decisions = True
    s.reviewed_steps = ["s2"]
    s.decisions = [
        Decision(id="D1", agent="policy", action="exclude_column", column="leak", rationale="tool says so",
                 auto_approved=True, status="approved"),
        Decision(id="D2", agent="principal", action="exclude_column", column="cust_id", rationale="an id",
                 status="approved"),
        Decision(id="D3", agent="principal", action="keep_column", column="balance", rationale="plausible",
                 status="approved"),
        Decision(id="D4", agent="principal", action="note", rationale="class imbalance", status="approved"),
    ]  # fmt: skip
    return s


def test_needs_review_until_approved(state):
    s = state
    assert needs_review(s)
    apply_review(s, [])
    assert not needs_review(s) and s.human_review.status == "approved"
    s.review_decisions, s.human_review = False, None
    assert not needs_review(s)


def test_payload_marks_policy_exclusions_as_needing_a_reason(state):
    items = {i["decision_id"]: i for i in review_payload(state)["items"]}
    assert items["D1"]["kind"] == "policy_exclusion" and items["D1"]["reason_required"]
    assert items["D2"]["kind"] == "principal_exclusion" and not items["D2"]["reason_required"]
    assert items["D3"]["kind"] == "principal_keep" and items["D4"]["kind"] == "note"


def test_overriding_a_policy_exclusion_without_a_reason_is_refused_and_changes_nothing(state):
    s = state
    with pytest.raises(ReviewError) as exc:
        apply_review(s, [ReviewAction(decision_id="D1", action="override", reason=" ")])
    assert "needs a typed reason" in exc.value.problems[0]
    assert len(s.decisions) == 4 and s.human_review is None and "leak" in s.excluded_columns()


def test_overrides_become_reviewer_decisions_with_the_right_effect(state):
    s = state
    added = apply_review(
        s,
        [
            ReviewAction(
                decision_id="D1", action="override", reason="Known before the event; the owner confirmed it."
            ),
            ReviewAction(decision_id="D2", action="override"),
            ReviewAction(decision_id="D3", action="override", reason="too noisy"),
            ReviewAction(decision_id="D4", action="override"),
        ],
    )
    assert [(d.agent, d.action, d.column) for d in added] == [
        ("user", "override_keep", "leak"),
        ("user", "keep_column", "cust_id"),
        ("user", "exclude_column", "balance"),
    ]
    assert s.excluded_columns() == ["balance"]
    assert s.overridden_columns() == ["leak"]  # the report and the Critic flag this
    assert next(d for d in s.decisions if d.id == "D4").status == "rejected"


def test_unknown_or_duplicate_answers_are_problems(state):
    s = state
    probs = validate_actions(
        s,
        [ReviewAction(decision_id="D9", action="approve"), ReviewAction(decision_id="D2", action="approve"),
         ReviewAction(decision_id="D2", action="override")],
    )  # fmt: skip
    assert any("D9" in p for p in probs) and any("answered twice" in p for p in probs)
