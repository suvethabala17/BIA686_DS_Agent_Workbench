"""Explainer agent: what drives the chosen model's predictions, in plain business language.

The model explained is the one the Model Builder's leaderboard selected (filled in by code as ``cv_ref``).
``shap_global`` (mean |SHAP| over a seeded train sample) and ``shap_local`` (a few out-of-fold rows) are tools:
the right explainer per family is chosen inside them (TreeExplainer for trees, exact coefficients for linear).
The agent only interprets. The SHAP bar and beeswarm charts are drawn by code afterwards.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.common import (
    NUMBER_RULES,
    FindingDraft,
    add_findings,
    call_tool,
    finding_problems,
    run_names,
)
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult, compact_result
from dsagent.core.context import ToolContext
from dsagent.core.plan import EXPLAINER
from dsagent.core.refs import RefResolver
from dsagent.core.state import PlanStep, RunState

logger = logging.getLogger("dsagent.agents.explainer")

EXPLAIN_TOOLS: tuple[str, ...] = ("shap_global", "shap_local", "shap_bar", "shap_beeswarm")

SYSTEM_PROMPT = f"""You are the Explainer of a data-science workbench. You explain the chosen model to a \
business reader. The system has already run shap_global and shap_local on it and shows you the results with \
their output ids; you need no tool calls, just call submit_explanation with 2-4 findings: which features matter \
most and how concentrated the importance is (cite features[0].share and top3_share of the shap_global output), \
what that means for the business in plain words (no SHAP jargon), and one example of an individual prediction \
from shap_local. SHAP shows what the model relies on, not what causes the outcome; say so once. If a top \
feature looks like it could only be known after the outcome, flag it.

{NUMBER_RULES}"""


class Explanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[FindingDraft] = Field(min_length=1, max_length=5)


EXPLAIN_SPEC = AgentSpec(name=EXPLAINER, allowed_tools=EXPLAIN_TOOLS, system_prompt=SYSTEM_PROMPT)


def selected_ref(state: RunState) -> str:
    sel = next((e for e in state.experiments if e.selected and e.ref), None)
    if sel is None or sel.ref is None:
        raise ValueError("No selected model: the modeling step must finish before explaining.")
    return sel.ref


def run_explain_step(runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext) -> TurnResult:
    if ctx.paths is None:
        raise ValueError("The Explainer needs a persisted run.")
    ref = selected_ref(state)
    since = len(state.tool_calls)
    resolver = RefResolver(ctx.paths, state)
    names_fn = lambda: run_names(state, ctx)  # noqa: E731 - feature names appear once shap_global has run

    def validate(rep: Explanation) -> list[str]:
        problems = finding_problems(rep.findings, state, resolver, names_fn(), ("explain",))
        if not any(r.tool == "shap_global" and r.ok for r in state.tool_calls[since:]):
            problems.append("run shap_global before submitting")
        return problems

    submission = Submission(
        name="submit_explanation",
        model=Explanation,
        description="Submit the explanation findings. Call once.",
        validate=validate,
    )
    sel = next(e for e in state.experiments if e.selected)
    # SHAP and the charts are mechanical: run in code, as the Explainer; the agent only interprets
    sg = call_tool(ctx, EXPLAIN_SPEC, "shap_global", cv_ref=ref)
    sl = call_tool(ctx, EXPLAIN_SPEC, "shap_local", cv_ref=ref, k=3)
    call_tool(ctx, EXPLAIN_SPEC, "shap_bar", ref=sg.output_id)
    call_tool(ctx, EXPLAIN_SPEC, "shap_beeswarm", ref=sg.output_id)
    task = (
        f"STEP explain. Goal: {state.goal.text}. Target {state.dataset.target} ({state.dataset.task_type}). "
        f"Chosen model: {sel.model_family}. Results:\n"
        + compact_result(sg, max_chars=2400)
        + "\n"
        + compact_result(sl, max_chars=2400)
        + "\nCall submit_explanation."
    )
    res = runtime.run_turn(EXPLAIN_SPEC, step=step.id, task=task, ctx=ctx, submission=submission, tools=())
    if res.ok:
        add_findings(state, EXPLAINER, res.submitted.findings, "explain")
    return res
