"""Feature Engineer agent: proposes declarative FeatureSpecs and keeps one only if it earns its place.

What code (not the prompt) guarantees:

- **Exclusions.** Every spec the agent sends is rewritten to also drop the columns the Principal excluded
  (``with_exclusions``), and a spec that still READS an excluded column (e.g. through a ratio) is rejected. An
  excluded column can therefore never reach a FeatureSpec.
- **Baseline.** The plain baseline spec (defaults + the exclusions) is scored first, by code. Every candidate
  is compared with it on identical CV folds (TRAIN only) by ``evaluate_feature_set_cv``; the comparison and
  its "more than one standard error" verdict are computed by that tool.
- **Selection.** At most two candidates. The agent may keep one only if the tool says it beat the baseline by
  more than one standard error; otherwise the baseline spec stays. The submission is checked against the tool
  outputs, so the agent cannot claim a win the numbers do not show.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dsagent.agents.common import (
    NUMBER_RULES,
    FindingDraft,
    add_findings,
    call_tool,
    finding_problems,
    run_names,
    turn_outputs,
)
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, ToolArgError, TurnResult
from dsagent.core.context import ToolContext
from dsagent.core.plan import FEATURE_ENGINEER
from dsagent.core.refs import RefResolver
from dsagent.core.state import PlanStep, RunState
from dsagent.tools.features import FeatureSpec, FeatureSpecError, spec_input_columns, with_exclusions

logger = logging.getLogger("dsagent.agents.feature_engineer")

FE_TOOLS: tuple[str, ...] = ("validate_feature_spec", "evaluate_feature_set_cv", "build_pipeline")
MAX_CANDIDATES = 2
REFERENCE_FAMILY = "lightgbm"  # the reference model every spec is scored with

SYSTEM_PROMPT = f"""You are the Feature Engineer of a data-science workbench. You design feature sets as a \
declarative FeatureSpec (a JSON list of allowed transforms), never as code, and you judge them only by tool \
results.

FeatureSpec: {{"steps": [...], "auto_default": true}}. Step ops: drop, impute, scale, onehot, target_encode, \
datetime_parts, log, ratio, interaction (ratio: numerator, denominator; interaction: columns). Defaults already \
handle missing values, categories and dates, so propose only changes that could plausibly add signal: ratios or \
interactions of numeric columns, log of skewed money/count columns, target_encode for a high-cardinality \
categorical column. Excluded columns are removed from every spec by the system; do not use them.

How to work: call evaluate_feature_set_cv with a candidate `spec` (call two candidates together in one reply). \
The system compares it with the plain baseline spec on identical folds and reports `gain`, `se` (one standard \
error) and `beats_compared`. Try at most {MAX_CANDIDATES} candidate specs. Then call submit_features: keep a \
candidate (chosen_spec_id) ONLY if its result says beats_compared is true; otherwise leave chosen_spec_id \
null (the baseline spec stays) and say so. Write 1-3 findings (category "feature").

{NUMBER_RULES}"""


class FeatureChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chosen_spec_id: str | None = Field(
        None,
        description="spec_id of the candidate to keep (from the tool results), or null for the baseline.",
    )
    findings: list[FindingDraft] = Field(min_length=1, max_length=4)

    @field_validator("chosen_spec_id", mode="before")
    @classmethod
    def _null_words(cls, v):
        """Models sometimes write the baseline choice as the word null / none / baseline."""
        return None if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "baseline") else v


FE_SPEC = AgentSpec(name=FEATURE_ENGINEER, allowed_tools=FE_TOOLS, system_prompt=SYSTEM_PROMPT)


def baseline_spec(state: RunState) -> FeatureSpec:
    """The plain spec: defaults plus the Principal's exclusions."""
    return with_exclusions(FeatureSpec(), state.excluded_columns())


class SpecGuard:
    """``arg_hook`` for the Feature Engineer's turn: applies the exclusions to every spec, rejects specs that
    still read an excluded column, and limits the number of distinct candidates."""

    def __init__(self, state: RunState, ctx: ToolContext) -> None:
        self.state, self.ctx = state, ctx
        self.excluded = state.excluded_columns()
        self.baseline = baseline_spec(state)
        self.seen: dict[str, FeatureSpec] = {}

    def _clean(self, raw: Any, field: str) -> FeatureSpec:
        try:
            spec = FeatureSpec.model_validate(raw if raw is not None else {})
        except ValueError as exc:
            raise ToolArgError(f"invalid {field}: {str(exc)[:200]}") from None
        spec = with_exclusions(spec, self.excluded)
        try:
            reads = set(spec_input_columns(spec, list(self.ctx.columns), self.ctx.target))
        except FeatureSpecError:
            return spec  # the tool reports the details to the agent
        bad = sorted(reads & set(self.excluded))
        if bad:
            raise ToolArgError(
                f"{field} reads excluded column(s) {bad}. Excluded columns must not be used by any step "
                "(not even inside a ratio or interaction)."
            )
        return spec

    def __call__(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self._clean(args.get("spec"), "spec")
        args = {**args, "spec": spec.model_dump(mode="json")}
        if spec.spec_id != self.baseline.spec_id:
            if spec.spec_id not in self.seen and len(self.seen) >= MAX_CANDIDATES:
                raise ToolArgError(
                    f"at most {MAX_CANDIDATES} candidate specs may be tried; "
                    f"already tried: {', '.join(self.seen)}"
                )
            self.seen[spec.spec_id] = spec
        if tool == "evaluate_feature_set_cv":
            args["compare_to"] = self.baseline.model_dump(mode="json")
        return args


def make_validator(state: RunState, ctx: ToolContext, guard: SpecGuard, since: int, resolver: RefResolver):
    names = run_names(state, ctx)

    def validate(choice: FeatureChoice) -> list[str]:
        problems = finding_problems(choice.findings, state, resolver, names, ("feature",))
        if choice.chosen_spec_id is not None:
            sid = choice.chosen_spec_id
            if sid not in guard.seen:
                problems.append(
                    f"chosen_spec_id {sid!r} is not a candidate you evaluated (evaluated: "
                    f"{list(guard.seen) or 'none'}); use null to keep the baseline spec"
                )
            else:
                wins = [
                    o
                    for _, o in turn_outputs(ctx, state, "evaluate_feature_set_cv", since)
                    if o["scored"]["spec_id"] == sid
                    and (o.get("compared") or {}).get("spec_id") == guard.baseline.spec_id
                    and o.get("beats_compared") is True
                ]
                if not wins:
                    problems.append(
                        f"candidate {sid} did not beat the baseline spec by more than one standard error "
                        "(beats_compared is not true), so it cannot be kept; use null"
                    )
        return problems

    return validate


def feature_task(state: RunState, base_output_id: str, base_summary: str, reason: str | None) -> str:
    view = state.view_for(FEATURE_ENGINEER)
    view.pop("findings", None)
    view.pop("plan", None)
    view.pop("warnings", None)
    view.pop("experiments", None)
    audit = [
        {"severity": f.severity, "title": f.title, "columns": f.columns}
        for f in state.findings
        if f.agent == "data_auditor" and f.severity in ("medium", "high", "critical")
    ]
    task = (
        f"STEP features. Goal: {state.goal.text}. Target {state.dataset.target} ({state.dataset.task_type}), "
        f"metric {state.goal.metric or 'default'}.\n"
        f"Baseline spec already scored by the system: {base_output_id}: {base_summary}\n"
        f"Excluded columns (never usable): {state.excluded_columns() or 'none'}.\n"
        f"Audit issues: {json.dumps(audit, separators=(',', ':'))}\n"
        f"Dataset: {json.dumps(view['dataset'], separators=(',', ':'))}\n"
        "Propose and evaluate candidate specs, then call submit_features."
    )
    if reason:
        task += f"\nThe Critic sent this step back. Reason: {reason}"
    return task


def run_feature_step(
    runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext, reason: str | None = None
) -> TurnResult:
    """One Feature Engineer turn. On success ``state.feature_spec`` holds the chosen spec (with the exclusions
    applied) and the findings are recorded. The baseline spec is scored first, by code."""
    if ctx.paths is None:
        raise ValueError("The Feature Engineer needs a persisted run.")
    guard = SpecGuard(state, ctx)
    resolver = RefResolver(ctx.paths, state)
    since = len(state.tool_calls)
    base = call_tool(
        ctx,
        FE_SPEC,
        "evaluate_feature_set_cv",
        spec=guard.baseline.model_dump(mode="json"),
        family=REFERENCE_FAMILY,
    )
    submission = Submission(
        name="submit_features",
        model=FeatureChoice,
        description="Submit the chosen feature spec (or null for the baseline) with findings. Call once.",
        validate=make_validator(state, ctx, guard, since, resolver),
    )
    res = runtime.run_turn(
        FE_SPEC,
        step=step.id,
        task=feature_task(state, base.output_id or "", base.summary, reason),
        ctx=ctx,
        submission=submission,
        # both are hidden from the LLM's schema (the baseline spec would otherwise be described twice)
        fixed_args={"family": REFERENCE_FAMILY, "compare_to": guard.baseline.model_dump(mode="json")},
        arg_hook=guard,
    )
    if res.ok:
        choice: FeatureChoice = res.submitted
        spec = guard.baseline if choice.chosen_spec_id is None else guard.seen[choice.chosen_spec_id]
        state.feature_spec = spec.model_dump(mode="json")
        add_findings(state, FEATURE_ENGINEER, choice.findings, "feature")
    return res


def use_baseline_spec(state: RunState) -> None:
    """Fallback when the agent could not finish: continue with the plain baseline spec (a warning is added by
    the caller)."""
    state.feature_spec = baseline_spec(state).model_dump(mode="json")
