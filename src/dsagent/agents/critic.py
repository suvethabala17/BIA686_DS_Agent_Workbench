"""Critic agent: adversarial review of the whole run, grounded in three deterministic checklists.

Code runs ``verify_numbers``, ``leakage_checklist`` and ``methodology_checklist`` first (no LLM), then ONE LLM
turn interprets the results and returns a verdict:

- ``sign_off``: the work is sound. Allowed only when no CRITICAL check failed (enforced by the validator);
- ``reopen``: send ONE earlier step back (features, modeling or explain) with a reason; at most
  ``limits.agents.max_reopens`` times per run (default 1);
- ``block``: a critical check failed and nothing can be fixed (or no reopen is left): the run stops before the
  final evaluation.

A failed critical check therefore always blocks the final evaluation: it cannot be signed off, and
``final_holdout_evaluation`` itself refuses to run without ``critic_signoff``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.auditor import prose_problems
from dsagent.agents.clustering import CLUSTER_CRITIC_SPEC, cluster_checklists, cluster_critic_task
from dsagent.agents.common import (
    NUMBER_RULES,
    FindingDraft,
    add_findings,
    call_tool,
    finding_problems,
    load_tool_output,
    missing_check_problems,
    run_names,
)
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult
from dsagent.core.context import ToolContext
from dsagent.core.plan import CRITIC
from dsagent.core.refs import RefResolver
from dsagent.core.state import PlanStep, RunState, StepKind

logger = logging.getLogger("dsagent.agents.critic")

CRITIC_TOOLS: tuple[str, ...] = (
    "cluster_checklist",
    "verify_numbers",
    "leakage_checklist",
    "methodology_checklist",
    "overfit_gap",
)
REOPENABLE: tuple[StepKind, ...] = (StepKind.features, StepKind.cluster, StepKind.modeling, StepKind.explain)

SYSTEM_PROMPT = f"""You are the Critic of a data-science workbench: an adversarial reviewer. Three \
deterministic checklists (number verification, leakage, methodology) have already been run by tools; you \
interpret their results and decide. You never calculate anything.

Verdicts: "sign_off" when the work is sound (never allowed while a CRITICAL check failed); "reopen" to send ONE \
earlier step back (features, modeling or explain) with a reason when something fixable is wrong; "block" when a \
critical check failed and cannot be fixed, or no reopen is left. A failing non-critical check is a caveat: \
mention it, it does not block. Write 1-4 findings (category "critique"): what you checked, what failed or is \
weak, and what the reader should be careful about. The held-out test evaluation is a later step: it runs \
AFTER your sign-off, exactly once. So it having no result yet is expected, not a defect; judge only whether \
the held-out split is still untouched and the evidence so far is sound. Cite ONLY these fields of a checklist output: summary, passed, n_failed, n_failed_critical, and checks[id=<check id>].detail (or .passed). Example: \
{{{{ref:methodology_checklist-050.checks[id=baseline_beaten].detail}}}} or \
{{{{ref:methodology_checklist-050.n_failed_critical}}}}.

{NUMBER_RULES}"""


class CriticVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["sign_off", "reopen", "block"]
    reopen_step: Literal["features", "cluster", "modeling", "explain"] | None = Field(
        None, description="Required for reopen: the earlier step to send back."
    )
    reason: str = Field(
        max_length=400,
        description="Why (required for reopen and block). Numbers only as {{ref:...}} placeholders.",
    )
    findings: list[FindingDraft] = Field(min_length=1, max_length=5)


CRITIC_SPEC = AgentSpec(name=CRITIC, allowed_tools=CRITIC_TOOLS, system_prompt=SYSTEM_PROMPT)


def run_checklists(ctx: ToolContext) -> dict[str, tuple[str, dict[str, Any]]]:
    """Run the three checklists as the Critic. Returns ``{tool: (output_id, output)}``."""
    out = {}
    for name, kwargs in (
        ("verify_numbers", {}),
        ("leakage_checklist", {"stage": "before_final"}),
        ("methodology_checklist", {}),
    ):
        o = call_tool(ctx, CRITIC_SPEC, name, **kwargs)
        out[name] = (o.output_id or "", load_tool_output(ctx, o.output_id or ""))
    return out


def failed_critical(results: dict[str, tuple[str, dict[str, Any]]]) -> list[str]:
    return [c["id"] for _, o in results.values() for c in o["checks"] if not c["passed"] and c["critical"]]


def reopens_left(state: RunState) -> int:
    return max(0, state.limits.agents.max_reopens - len(state.reopens))


def _compact_results(results: dict[str, tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for name, (oid, o) in results.items():
        out[name] = {
            "output_id": oid,
            "summary": o["summary"],
            "failed": [
                {"id": c["id"], "critical": c["critical"], "detail": c["detail"][:300]}
                for c in o["checks"]
                if not c["passed"]
            ],
            "passed_ids": [c["id"] for c in o["checks"] if c["passed"]],
        }
    return out


def _goal_check(results: dict[str, tuple[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]] | None:
    oid, out = results.get("methodology_checklist", ("", {}))
    chk = next((c for c in out.get("checks", []) if c["id"] == "goal_targets_met"), None)
    return (oid, chk) if chk else None


def critic_task(state: RunState, results: dict[str, tuple[str, dict[str, Any]]]) -> str:
    sel = next((e for e in state.experiments if e.selected), None)
    plan = [f"{s.id}:{s.kind.value}:{s.status}" for s in state.plan.steps] if state.plan else []
    goal = ""
    if (gc := _goal_check(results)) is not None:
        oid, chk = gc
        goal = (
            f"USER-STATED TARGETS (checked by code with threshold_analysis on the selected model): "
            f"{'passed' if chk['passed'] else 'FAILED'}: {chk['detail']}\nOne finding MUST report this result: "
            f"cite {{{{ref:{oid}.checks[id=goal_targets_met].detail}}}}. Do not call the target unverified.\n"
        )
    return (
        f"STEP critique. Goal: {state.goal.text}. Target {state.dataset.target} ({state.dataset.task_type}); "
        f"metric {state.goal.metric}. Selected model: {sel.model_family if sel else 'none'}. "
        f"Excluded columns: {state.excluded_columns() or 'none'}. Plan: {plan}.\n"
        f"Reopens used: {len(state.reopens)} of {state.limits.agents.max_reopens}.\n"
        "The held-out evaluation runs after sign-off.\n"
        f"{goal}"
        f"Checklist results: {json.dumps(_compact_results(results), separators=(',', ':'), ensure_ascii=False)}\n"
        "Decide with submit_critique."
    )


def make_validator(state: RunState, ctx: ToolContext, results, resolver: RefResolver):
    critical = failed_critical(results)
    goal = _goal_check(results)

    def validate(v: CriticVerdict) -> list[str]:
        names = run_names(state, ctx)
        problems = finding_problems(v.findings, state, resolver, names, ("critique",))
        problems += prose_problems(v.reason, "reason", resolver, names)
        problems += missing_check_problems(v.reason, "reason", state)
        if goal is not None:
            oid = goal[0]
            cites = any(
                ev.output_id == oid and "goal_targets_met" in ev.field
                for f in v.findings
                for ev in f.evidence
            )
            if not cites:
                problems.append(
                    f"report the user-stated targets: one finding must cite {oid} field "
                    "checks[id=goal_targets_met].detail as evidence"
                )
        if v.verdict == "sign_off" and critical:
            problems.append(
                f"cannot sign off: critical check(s) failed: {', '.join(critical)}. Reopen a step or block"
            )
        if v.verdict == "block" and not critical:
            problems.append("no critical check failed, so there is nothing to block: sign off or reopen")
        if v.verdict == "reopen":
            if reopens_left(state) <= 0:
                problems.append("no reopen is left in this run: sign off or block")
            kinds = {s.kind.value for s in state.plan.steps} if state.plan else set()
            if v.reopen_step is None:
                problems.append(
                    "reopen needs reopen_step (cluster or explain)"
                    if state.is_clustering
                    else "reopen needs reopen_step (features, modeling or explain)"
                )
            elif v.reopen_step not in kinds:
                problems.append(f"the plan has no {v.reopen_step} step to reopen")
        if v.verdict in ("reopen", "block") and not v.reason.strip():
            problems.append(f"{v.verdict} needs a reason")
        return problems

    return validate


def run_critique_step(
    runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext
) -> tuple[TurnResult, CriticVerdict | None, dict[str, tuple[str, dict[str, Any]]]]:
    """Run the checklists, then the Critic's turn. The graph applies the verdict (sign-off / reopen / block).
    Returns ``(turn result, verdict or None, checklist results)``."""
    if ctx.paths is None:
        raise ValueError("The Critic needs a persisted run.")
    state.critic_signoff = False
    clustering = state.is_clustering
    results = cluster_checklists(ctx) if clustering else run_checklists(ctx)
    resolver = RefResolver(ctx.paths, state)
    submission = Submission(
        name="submit_critique",
        model=CriticVerdict,
        description="Submit the verdict (sign_off | reopen | block) with findings. Call once.",
        validate=make_validator(state, ctx, results, resolver),
    )
    res = runtime.run_turn(
        CLUSTER_CRITIC_SPEC if clustering else CRITIC_SPEC,
        step=step.id,
        task=cluster_critic_task(state, results) if clustering else critic_task(state, results),
        ctx=ctx,
        submission=submission,
        tools=(),
    )
    if not res.ok:
        return res, None, results
    verdict: CriticVerdict = res.submitted
    add_findings(state, CRITIC, verdict.findings, "critique")
    return res, verdict, results
