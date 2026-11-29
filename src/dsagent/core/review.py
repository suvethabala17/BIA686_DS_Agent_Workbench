"""Human review of the proposed Decisions (Phase 6, "review decisions" run option). Pure functions of RunState.

After the Principal's review the graph pauses (LangGraph ``interrupt``) and a person sees every Decision so far:
policy exclusions (from tool evidence), the Principal's exclusions / keeps, and notes. For each one they either
APPROVE it or OVERRIDE it:

- override a POLICY exclusion   -> a ``user`` ``override_keep`` Decision. A typed reason is REQUIRED; the report
  shows it as a red alert and the Critic's leakage checklist reports it (as for any override).
- override a Principal exclusion -> a ``user`` ``keep_column`` Decision.
- override a Principal keep      -> a ``user`` ``exclude_column`` Decision.
- override a note                -> the note is marked ``rejected``.

The reviewer's reason is their own words: it is shown verbatim, attributed to the reviewer, and exempt from the
"numbers only as tool references" rule that applies to LLM prose. Nothing here calls an LLM.
"""

from __future__ import annotations

from typing import Any

from dsagent.core.state import Decision, HumanReview, ReviewAction, RunState, utcnow

MIN_REASON_CHARS = 8
REVIEWER = "user"


class ReviewError(ValueError):
    """The submitted review is not acceptable. ``problems`` lists each issue."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def needs_review(state: RunState) -> bool:
    """True while the run should be paused for a person (the route function's view)."""
    if not state.review_decisions or not state.reviewed_steps:
        return False
    return state.human_review is None or state.human_review.status != "approved"


def reviewable(state: RunState) -> list[Decision]:
    """The decisions a person reviews: everything recorded so far except the reviewer's own."""
    return [d for d in state.decisions if d.agent != REVIEWER]


def kind_of(d: Decision) -> str:
    """policy_exclusion | principal_exclusion | principal_keep | override | note."""
    if d.agent == "policy":
        return "policy_exclusion"
    if d.action == "exclude_column":
        return "principal_exclusion"
    if d.action == "keep_column":
        return "principal_keep"
    if d.action == "override_keep":
        return "override"
    return "note"


def review_payload(state: RunState, resolve=None) -> dict[str, Any]:
    """What the review screen shows (and what ``interrupt`` carries). ``resolve`` turns ``{{ref:...}}`` text
    into readable text (a ``RefResolver.resolve``); without it the raw text is shown."""

    def text(s: str) -> str:
        if resolve is None:
            return s
        try:
            return resolve(s)
        except Exception:  # noqa: BLE001 - a display helper never fails the pause
            return s

    items = []
    for d in reviewable(state):
        k = kind_of(d)
        items.append(
            {
                "decision_id": d.id,
                "kind": k,
                "by": d.agent,
                "action": d.action,
                "column": d.column,
                "status": d.status,
                "rationale": text(d.rationale),
                "evidence": [f"{e.output_id}.{e.field}" for e in d.evidence],
                "reason_required": k == "policy_exclusion",
            }
        )
    return {
        "run_id": state.run_id,
        "target": state.dataset.target,
        "excluded_now": state.excluded_columns(),
        "items": items,
    }


def validate_actions(state: RunState, actions: list[ReviewAction]) -> list[str]:
    """Every problem with a submitted review (empty = acceptable)."""
    shown = {d.id: d for d in reviewable(state)}
    problems: list[str] = []
    seen: set[str] = set()
    for a in actions:
        d = shown.get(a.decision_id)
        if d is None:
            problems.append(f"{a.decision_id}: not a decision under review")
            continue
        if a.decision_id in seen:
            problems.append(f"{a.decision_id}: answered twice")
        seen.add(a.decision_id)
        if (
            a.action == "override"
            and kind_of(d) == "policy_exclusion"
            and len(a.reason.strip()) < MIN_REASON_CHARS
        ):
            problems.append(
                f"{a.decision_id}: overriding the policy exclusion of '{d.column}' needs a typed reason "
                f"(at least {MIN_REASON_CHARS} characters)"
            )
        if a.action == "override" and kind_of(d) == "override":
            problems.append(f"{a.decision_id}: an override cannot itself be overridden here")
    return problems


def apply_review(state: RunState, actions: list[ReviewAction]) -> list[Decision]:
    """Record the person's answers. Unanswered decisions count as approved. Returns the new Decisions.

    Raises ``ReviewError`` for an unacceptable review (nothing is changed then)."""
    problems = validate_actions(state, actions)
    if problems:
        raise ReviewError(problems)
    shown = {d.id: d for d in reviewable(state)}
    added: list[Decision] = []
    for a in actions:
        if a.action != "override":
            continue
        d = shown[a.decision_id]
        k = kind_of(d)
        reason = a.reason.strip() or "Overridden by the reviewer."
        if k == "note":
            d.status = "rejected"
            continue
        action = {"policy_exclusion": "override_keep", "principal_exclusion": "keep_column"}.get(
            k, "exclude_column"
        )
        new = Decision(
            id=f"D{len(state.decisions) + 1}",
            agent=REVIEWER,
            action=action,  # type: ignore[arg-type]
            column=d.column,
            rationale=reason,
            finding_ids=list(d.finding_ids),
            evidence=list(d.evidence),
            auto_approved=False,
            status="approved",
        )
        state.decisions.append(new)
        added.append(new)
    hr = state.human_review or HumanReview(requested_at=utcnow())
    hr.status, hr.resolved_at, hr.actions = "approved", utcnow(), list(actions)
    hr.decision_ids = hr.decision_ids or list(shown)
    state.human_review = hr
    return added
