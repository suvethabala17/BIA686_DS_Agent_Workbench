"""Plan validation: the closed step vocabulary, who owns each step, and the prerequisites between steps.

``validate_plan`` is deterministic (no LLM). It FIXES what is mechanical and REJECTS what is illegal:

- fixes: missing prerequisite steps are inserted, steps are put in canonical order, ``depends_on`` is rebuilt,
  ids are renumbered, a missing agent is filled in, duplicate kinds are dropped (each becomes a note on the
  plan so the user can see what was changed);
- rejects (``PlanError``): an empty plan, an unknown step kind or agent, a step given to an agent that does
  not
  own that kind of work, a step whose ``depends_on`` names a step that is not in the plan.
"""

from __future__ import annotations

from dsagent.core.state import Plan, PlanStep, StepKind

PRINCIPAL = "principal"
DATA_AUDITOR = "data_auditor"
FEATURE_ENGINEER = "feature_engineer"
MODEL_BUILDER = "model_builder"
EXPLAINER = "explainer"
CRITIC = "critic"
AGENTS: tuple[str, ...] = (PRINCIPAL, DATA_AUDITOR, FEATURE_ENGINEER, MODEL_BUILDER, EXPLAINER, CRITIC)

# who does each kind of step
STEP_OWNER: dict[StepKind, str] = {
    StepKind.profile: DATA_AUDITOR,
    StepKind.quality: DATA_AUDITOR,
    StepKind.features: FEATURE_ENGINEER,
    StepKind.cluster: MODEL_BUILDER,
    StepKind.modeling: MODEL_BUILDER,
    StepKind.tuning: MODEL_BUILDER,
    StepKind.explain: EXPLAINER,
    StepKind.critique: CRITIC,
    StepKind.final_evaluation: PRINCIPAL,
    StepKind.report: PRINCIPAL,
}

# The clustering path (no target): no features / modeling / tuning / final evaluation steps.
CLUSTERING_CHAIN: tuple[StepKind, ...] = (
    StepKind.profile,
    StepKind.quality,
    StepKind.cluster,
    StepKind.explain,
    StepKind.critique,
    StepKind.report,
)
CLUSTERING_NEEDS: dict[StepKind, tuple[StepKind, ...]] = {
    StepKind.quality: (StepKind.profile,),
    StepKind.cluster: (StepKind.quality,),
    StepKind.explain: (StepKind.cluster,),
    StepKind.critique: (StepKind.explain,),
    StepKind.report: (StepKind.critique,),
}

# canonical order of the closed vocabulary
ORDER: tuple[StepKind, ...] = tuple(StepKind)

# a step of this kind may not exist without these (they are inserted when missing)
NEEDS: dict[StepKind, tuple[StepKind, ...]] = {
    StepKind.quality: (StepKind.profile,),
    StepKind.features: (StepKind.quality,),
    StepKind.modeling: (StepKind.features,),
    StepKind.tuning: (StepKind.modeling,),
    StepKind.explain: (StepKind.modeling,),
    StepKind.critique: (StepKind.modeling,),
    StepKind.final_evaluation: (StepKind.critique,),
    StepKind.report: (StepKind.final_evaluation,),
}

# optional steps that must come before this one when they are present
AFTER: dict[StepKind, tuple[StepKind, ...]] = {
    StepKind.explain: (StepKind.tuning,),
    StepKind.critique: (StepKind.explain, StepKind.tuning),
}


def reopen_chain(plan: Plan, kind: StepKind) -> list[PlanStep]:
    """The step of ``kind`` plus every step that depends on it, directly or through other steps, in plan
    order. This is what must be redone when the Critic sends ``kind`` back. Pure (nothing is modified)."""
    target = next((s for s in plan.steps if s.kind == kind), None)
    if target is None:
        raise ValueError(f"The plan has no {kind.value} step.")
    chain = {target.id}
    changed = True
    while changed:
        changed = False
        for s in plan.steps:
            if s.id not in chain and any(d in chain for d in s.depends_on):
                chain.add(s.id)
                changed = True
    return [s for s in plan.steps if s.id in chain]


class PlanError(ValueError):
    """The plan contains an illegal step and cannot be repaired mechanically."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("Illegal plan: " + "; ".join(problems))
        self.problems = problems


def validate_plan(plan: Plan, *, clustering: bool = False) -> Plan:
    """Return a repaired, canonical copy of ``plan`` or raise ``PlanError``. Pure and idempotent.

    ``clustering=True``: the clustering prerequisites apply and steps outside the clustering path are illegal;
    otherwise a ``cluster`` step is illegal."""
    problems: list[str] = []
    if not plan.steps:
        raise PlanError(["the plan has no steps"])
    ids = {s.id for s in plan.steps}
    for s in plan.steps:
        if s.agent and s.agent not in AGENTS:
            problems.append(f"step {s.id!r}: unknown agent {s.agent!r}")
        elif s.agent and s.agent != STEP_OWNER[s.kind]:
            problems.append(
                f"step {s.id!r}: {s.kind.value} belongs to {STEP_OWNER[s.kind]!r}, not {s.agent!r}"
            )
        bad = [d for d in s.depends_on if d not in ids]
        if bad:
            problems.append(f"step {s.id!r} depends on unknown step(s) {bad}")
    for s in plan.steps:
        if clustering and s.kind not in CLUSTERING_CHAIN:
            problems.append(f"step {s.id!r}: {s.kind.value} is not part of a clustering run")
        if not clustering and s.kind == StepKind.cluster:
            problems.append(f"step {s.id!r}: cluster is only for runs without a target")
    if problems:
        raise PlanError(problems)

    needs_of, after_of = (CLUSTERING_NEEDS, {}) if clustering else (NEEDS, AFTER)
    notes = list(plan.notes)
    by_kind: dict[StepKind, PlanStep] = {}
    for s in plan.steps:
        if s.kind in by_kind:
            notes.append(f"Dropped duplicate '{s.kind.value}' step {s.id!r}.")
        else:
            by_kind[s.kind] = s

    # insert missing prerequisites (transitively)
    changed = True
    while changed:
        changed = False
        for kind in list(by_kind):
            for need in needs_of.get(kind, ()):
                if need not in by_kind:
                    by_kind[need] = PlanStep(
                        id="",
                        kind=need,
                        agent=STEP_OWNER[need],
                        rationale=f"Added: required before {kind.value}.",
                    )
                    notes.append(
                        f"Added missing prerequisite step '{need.value}' (required by '{kind.value}')."
                    )
                    changed = True

    ordered = [by_kind[k] for k in ORDER if k in by_kind]
    new_id = {s.kind: f"s{i + 1}" for i, s in enumerate(ordered)}
    steps: list[PlanStep] = []
    for s in ordered:
        deps = [k for k in (*needs_of.get(s.kind, ()), *after_of.get(s.kind, ())) if k in by_kind]
        steps.append(
            s.model_copy(
                update={
                    "id": new_id[s.kind],
                    "agent": STEP_OWNER[s.kind],
                    "depends_on": [new_id[k] for k in deps],
                }
            )
        )
    return plan.model_copy(update={"steps": steps, "notes": notes})
