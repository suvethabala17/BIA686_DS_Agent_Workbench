"""Principal (supervisor) agent: plans the run and reviews the specialists' findings.

Two turns in Phase 2:

1. ``plan_run``: from the user's goal and a tool-made dataset summary, pick target / task type / metric when
   the
   user did not (using ``suggest_targets``, ``detect_task_type``, ``list_metrics_for_task``) and submit a
   ``PlanDraft``. If the target is genuinely ambiguous it adds a question instead of guessing. Code then
   checks
   the draft (``validate_plan`` repairs prerequisites and rejects illegal steps; the task type is always
   derived
   by a deterministic tool, never trusted from the LLM) and creates the held-out split once the target is
   known.
2. ``review_findings``: after the Data Auditor, read its findings and record ``Decision``s (e.g. exclude a
   leaked
   column), each with a rationale and evidence references. Every critical finding must receive an explicit
   decision. With ``RunState.auto_approve`` (default True) decisions take effect immediately; otherwise they
   wait
   with status ``pending_approval``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.auditor import evidence_problems, prose_problems
from dsagent.agents.clustering import (
    category_values,
    cluster_facts,
    cluster_fallback_summary,
    cluster_narrative_task,
    profile_of,
    unapplied_treatment_problems,
)
from dsagent.agents.common import (
    THRESHOLD_RULE,
    THRESHOLD_SOURCE,
    call_tool,
    load_tool_output,
    missing_check_problems,
    run_names,
    threshold_source_problems,
)
from dsagent.agents.explainer import selected_ref
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult
from dsagent.core.context import ToolContext
from dsagent.core.loading import infer_task_type
from dsagent.core.metrics import get_metric
from dsagent.core.plan import CLUSTERING_CHAIN, PRINCIPAL, STEP_OWNER, PlanError, validate_plan
from dsagent.core.refs import RefResolver
from dsagent.core.state import Decision, EvidenceRef, GoalTarget, Plan, PlanStep, RunState, StepKind
from dsagent.tools.clustering import PREPROCESSING_TEXT
from dsagent.tools.critique import goal_target_status

logger = logging.getLogger("dsagent.agents.principal")

# What the Principal's LLM turns may call (planning). The two tools below it are called by the graph, in
# code, for the Principal: ``final_holdout_evaluation`` (once, after the Critic's sign-off) and
# ``render_report`` (fills the report template). They are on the allowlist so ``call_tool`` accepts them.
PLAN_TOOLS: tuple[str, ...] = ("suggest_targets", "detect_task_type", "list_metrics_for_task")
PRINCIPAL_TOOLS: tuple[str, ...] = (
    *PLAN_TOOLS,
    "final_holdout_evaluation",
    "render_report",
    "export_pipeline_code",
    "save_final_model",
)

# A prediction run always ends the same way: tuning evidence, an explanation, the Critic, ONE final evaluation
# and the report. Code adds whichever of these the plan left out (the plan gets a note for each).
PREDICTION_CHAIN: tuple[StepKind, ...] = (
    StepKind.tuning,
    StepKind.explain,
    StepKind.critique,
    StepKind.final_evaluation,
    StepKind.report,
)
_PREDICTION_TRIGGERS = {StepKind.features, StepKind.modeling, StepKind.tuning, StepKind.explain}

SYSTEM_PROMPT = """You are the Principal (supervisor) of a data-science workbench with five specialists: \
Data Auditor, Feature Engineer, Model Builder, Explainer, Critic. You plan the run, review findings and write \
the executive summary. You never calculate numbers: tools do. Keep every text field short. Numbers (counts, \
scores, shares) may appear only as {{ref:<output_id>.<path>}} placeholders; shares and proportions are stored \
as fractions, so add |pct to show a percentage ({{ref:shap_global-020.top3_share|pct}} prints 45.2%; other \
formats: |int, |round2). Column names are plain text and may be written as is.

Planning: use suggest_targets / detect_task_type / list_metrics_for_task ONLY for what the user did not \
specify. Never override a target or metric the user gave. If the target is truly ambiguous, leave target null \
and add a question; do not guess. Plan steps come from this closed list (the system fixes order and missing \
prerequisites): profile, quality, features, modeling, tuning, explain, critique, final_evaluation, report. For \
a prediction goal plan the full chain; for a pure data-audit goal only profile and quality. Submit with \
submit_plan.

Reviewing: for each finding decide: exclude_column (a column that must not be used for modeling, e.g. leakage, \
an identifier, or a post-event field), keep_column (flagged but acceptable, say why) or note. Every critical \
finding needs an explicit decision for its columns, except columns the system already excluded by policy \
(leakage the tools measured, identifiers, constants): those stay excluded, and only an override_keep decision \
with a real rationale can keep one. Each exclude/keep decision needs evidence (output_id, \
field) copied from the finding's evidence list. Numbers in a rationale only as {{ref:<output_id>.<path>}} \
placeholders. Submit with submit_review."""

PRINCIPAL_SPEC = AgentSpec(name=PRINCIPAL, allowed_tools=PRINCIPAL_TOOLS, system_prompt=SYSTEM_PROMPT)


# ---- plan --------------------------------------------------------------------------------------------------
class DraftStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: StepKind
    rationale: str = Field("", max_length=160, description="Why this step (no digits).")


class PlanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str | None = Field(None, description="Target column if the user gave none; null if ambiguous.")
    metric: str | None = Field(None, description="Primary metric name from list_metrics_for_task, or null.")
    steps: list[DraftStep] = Field(min_length=1)
    questions: list[str] = Field(default_factory=list, description="Questions for the user (ambiguities).")
    notes: list[str] = Field(default_factory=list)


def draft_to_plan(draft: PlanDraft, *, clustering: bool = False) -> Plan:
    """Validated, repaired plan (raises PlanError). Agents are filled in from the closed ownership table.

    A prediction plan (anything from features onward) is completed with the closed tail: tuning, explain,
    critique, final_evaluation, report. Each added step gets a note, so the user can see what was changed."""
    steps = [
        PlanStep(id=f"d{i + 1}", kind=s.kind, agent=STEP_OWNER[s.kind], rationale=s.rationale)
        for i, s in enumerate(draft.steps)
    ]
    notes = list(draft.notes)
    allowed = set(CLUSTERING_CHAIN) if clustering else set(StepKind) - {StepKind.cluster}
    for s in steps:
        if s.kind not in allowed:
            notes.append(
                f"Dropped '{s.kind.value}': not part of a {'clustering' if clustering else 'prediction'} run."
            )
    steps = [s for s in steps if s.kind in allowed]
    kinds = {s.kind for s in steps}
    if clustering:
        for k in CLUSTERING_CHAIN:
            if k not in kinds:
                steps.append(
                    PlanStep(
                        id=f"c{len(steps) + 1}", kind=k, agent=STEP_OWNER[k], rationale="Added by the system."
                    )
                )
                notes.append(f"Added '{k.value}': every clustering run includes it.")
    elif kinds & _PREDICTION_TRIGGERS:
        for k in PREDICTION_CHAIN:
            if k not in kinds:
                steps.append(
                    PlanStep(
                        id=f"d{len(steps) + 1}", kind=k, agent=STEP_OWNER[k], rationale="Added by the system."
                    )
                )
                notes.append(
                    f"Added '{k.value}': every prediction run includes it (closed prediction chain)."
                )
    plan = Plan(steps=steps, questions=[] if clustering else list(draft.questions), notes=notes)
    return validate_plan(plan, clustering=clustering)


def make_plan_validator(state: RunState, df: pl.DataFrame):
    columns = df.columns

    def validate(draft: PlanDraft) -> list[str]:
        if state.is_clustering:
            problems = ["a clustering run has no target: leave target null"] if draft.target else []
            try:
                draft_to_plan(draft, clustering=True)
            except PlanError as exc:
                problems += exc.problems
            return problems
        problems: list[str] = []
        target = state.goal.target or draft.target
        if state.goal.target is None and draft.target is not None and draft.target not in columns:
            problems.append(f"target {draft.target!r} is not a column of the dataset")
            target = None
        if target is None and not draft.questions:
            problems.append("no target was chosen: either pick one or add a question for the user")
        task = infer_task_type(df[target])[0] if target in columns else None
        if target in columns and task is None:
            problems.append(f"column {target!r} cannot be a prediction target")
        # A metric the USER gave is never the LLM's to fix (the graph drops an invalid one with a warning).
        if state.goal.metric is None and draft.metric and task:
            try:
                get_metric(draft.metric, task)
            except KeyError as exc:
                problems.append(f"metric {draft.metric!r} is not valid for a {task} target ({exc.args[0]})")
        try:
            draft_to_plan(draft)
        except PlanError as exc:
            problems += exc.problems
        return problems

    return validate


def plan_task(state: RunState, dataset_summary: str) -> str:
    g = state.goal
    given = {
        "target": g.target or "NOT GIVEN (choose one, or ask)",
        "metric": g.metric or "NOT GIVEN (choose from list_metrics_for_task for the task type)",
        "time_column": state.dataset.time_column or "none",
        "constraints": [c.label() if isinstance(c, GoalTarget) else c for c in g.constraints] or "none",
    }
    targets = (
        "The goal's performance targets were parsed by code and are checked automatically on the selected model "
        "(threshold_analysis). Do not restate their numbers in step rationales; say 'the recall target'.\n"
        if g.targets()
        else ""
    )
    view = state.view_for(PRINCIPAL)
    view.pop("findings", None)
    view.pop("decisions", None)
    view.pop("plan", None)
    if state.is_clustering:
        return (
            f"USER GOAL: {g.text}\nThis is a CLUSTERING run (no target): the aim is to find groups of similar rows. "
            "Leave target and metric null and ask no questions. Plan the steps profile, quality, cluster, explain, "
            f"critique, report.\nDataset summary: {dataset_summary}\n"
            f"Run state: {json.dumps(view, separators=(',', ':'), default=str)}\nTask: produce the plan with submit_plan."
        )
    return (
        f"USER GOAL: {g.text}\nUser-specified: {json.dumps(given)}\nDataset summary: {dataset_summary}\n"
        f"Run state: {json.dumps(view, separators=(',', ':'), default=str)}\n"
        f"{targets}"
        "Task: produce the plan with submit_plan."
    )


def plan_run(
    runtime: AgentRuntime, state: RunState, ctx: ToolContext, df: pl.DataFrame, dataset_summary: str
) -> tuple[TurnResult, PlanDraft | None]:
    """The Principal's planning turn. Does NOT mutate the plan; the graph applies a successful draft."""
    submission = Submission(
        name="submit_plan",
        model=PlanDraft,
        description="Submit the plan: target (if you chose it), metric, steps, and questions for the user.",
        validate=make_plan_validator(state, df),
    )
    res = runtime.run_turn(
        PRINCIPAL_SPEC,
        step="plan",
        task=plan_task(state, dataset_summary),
        ctx=ctx,
        submission=submission,
        tools=() if state.is_clustering else PLAN_TOOLS,
    )
    return res, (res.submitted if res.ok else None)


# ---- review -> decisions ---------------------------------------------------------------------------------
class DecisionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["exclude_column", "keep_column", "override_keep", "note"]
    column: str | None = Field(None, description="Required for exclude_column / keep_column / override_keep.")
    rationale: str = Field(max_length=420, description="Why. Numbers only as {{ref:...}} placeholders.")
    finding_ids: list[str] = Field(default_factory=list, description="Finding ids this decision answers.")
    evidence: list[EvidenceRef] = Field(
        default_factory=list, description="(output_id, field) copied from the findings' evidence."
    )


class ReviewDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[DecisionDraft] = Field(default_factory=list, max_length=20)


def make_review_validator(state: RunState, resolver: RefResolver):
    columns = [c.name for c in state.dataset.columns]
    finding_ids = {f.id for f in state.findings}
    policy = set(state.policy_excluded_columns())  # already excluded by code, from tool outputs

    def validate(draft: ReviewDraft) -> list[str]:
        problems: list[str] = []
        seen: set[str] = set()
        for i, d in enumerate(draft.decisions):
            tag = f"decision {i + 1}"
            if d.action in ("exclude_column", "keep_column", "override_keep"):
                if d.column not in columns:
                    problems.append(f"{tag}: column {d.column!r} is not a dataset column")
                elif d.column == state.dataset.target:
                    problems.append(f"{tag}: the target column cannot be excluded or kept as a feature")
                elif d.column in seen:
                    problems.append(f"{tag}: more than one decision for column {d.column!r}")
                else:
                    seen.add(d.column)
                if not d.evidence:
                    problems.append(f"{tag}: {d.action} needs at least one evidence reference")
                if d.action == "keep_column" and d.column in policy:
                    problems.append(
                        f"{tag}: column {d.column!r} was excluded by policy (tool evidence); keep_column cannot "
                        "bring it back. To keep it anyway record override_keep with a rationale"
                    )
                if d.action == "override_keep":
                    if d.column not in policy:
                        problems.append(
                            f"{tag}: override_keep is only for a column excluded by policy; use keep_column"
                        )
                    if len(d.rationale.strip()) < 40:
                        problems.append(f"{tag}: override_keep needs a real rationale (why keep it?)")
            problems += prose_problems(d.rationale, f"{tag} rationale", resolver, columns)
            if state.is_clustering:
                problems += unapplied_treatment_problems(d.rationale, f"{tag} rationale")
            problems += evidence_problems(d.evidence, resolver, tag)
            bad = [x for x in d.finding_ids if x not in finding_ids]
            if bad:
                problems.append(f"{tag}: unknown finding id(s) {bad}")
        for f in state.findings:  # every critical finding must be answered (policy already answered some)
            missing = [c for c in f.columns if f.severity == "critical" and c not in seen and c not in policy]
            if missing:
                problems.append(
                    f"critical finding {f.id} ({', '.join(missing)}) has no exclude/keep decision"
                )
        return problems

    return validate


def review_task(state: RunState, resolver: RefResolver) -> str:
    items = []
    for f in state.findings:
        try:
            detail = resolver.resolve(f.detail)
        except Exception:  # noqa: BLE001 - validated at submission; stay defensive when re-reading old runs
            detail = f.detail
        items.append(
            {
                "id": f.id,
                "severity": f.severity,
                "category": f.category,
                "title": f.title,
                "columns": f.columns,
                "detail": detail,
                "evidence": [f"{e.output_id}.{e.field}" for e in f.evidence],
            }
        )
    d = state.dataset
    pol = state.policy_excluded_columns()
    policy_line = (
        f"Already excluded by policy from tool evidence (do not repeat these; keep_column cannot undo them, "
        f"only override_keep with a rationale can): {pol}.\n"
        if pol
        else ""
    )
    return (
        f"Review the Data Auditor's findings for the goal: {state.goal.text}\n"
        + (
            "No target: this is a clustering run; exclude columns that should not define similarity. "
            f"{PREPROCESSING_TEXT} Never write a decision that relies on any other treatment. "
            if state.is_clustering
            else f"Target: {d.target} ({d.task_type}). "
        )
        + f"Auto-approve decisions: {state.auto_approve}.\n"
        f"{policy_line}"
        f"Findings: {json.dumps(items, separators=(',', ':'), ensure_ascii=False)}\n"
        "Task: record decisions with submit_review "
        "(an empty list is allowed only if no finding needs action)."
    )


def review_findings(runtime: AgentRuntime, state: RunState, ctx: ToolContext) -> TurnResult:
    """The Principal's review turn. On success the decisions are appended to ``state.decisions``."""
    if ctx.paths is None:
        raise ValueError("Reviewing needs a persisted run so evidence can be checked.")
    resolver = RefResolver(ctx.paths, state)
    submission = Submission(
        name="submit_review",
        model=ReviewDraft,
        description="Submit the decisions about the findings. Call once.",
        validate=make_review_validator(state, resolver),
    )
    res = runtime.run_turn(
        PRINCIPAL_SPEC,
        step="review",
        task=review_task(state, resolver),
        ctx=ctx,
        submission=submission,
        tools=(),  # review needs no tools: it reads the findings
    )
    if res.ok:
        draft: ReviewDraft = res.submitted
        for d in draft.decisions:
            state.decisions.append(
                Decision(
                    id=f"D{len(state.decisions) + 1}",
                    action=d.action,
                    column=d.column,
                    rationale=d.rationale,
                    finding_ids=d.finding_ids,
                    evidence=d.evidence,
                    auto_approved=state.auto_approve,
                    status="approved" if state.auto_approve else "pending_approval",
                )
            )
    return res


# ---- final evaluation + report narrative -------------------------------------------------------------------
def run_export(state: RunState, ctx: ToolContext):
    """Generate ``pipeline.py`` + ``requirements.txt`` for the SELECTED model (a deterministic tool; no LLM).

    Needs the run's recorded configuration only (family, params, FeatureSpec, exclusions), so it never touches
    the held-out split. Returns ``None`` (and the caller logs) when there is nothing to export."""
    exp = next((e for e in state.experiments if e.selected), None)
    if exp is None or state.feature_spec is None or exp.model_family == "dummy":
        return None
    metric = exp.cv.get("metric")
    return call_tool(
        ctx,
        PRINCIPAL_SPEC,
        "export_pipeline_code",
        family=exp.model_family,
        params=exp.params,
        spec=state.feature_spec,
        metric=metric,
        recorded_cv_mean=exp.metrics.get(metric),
        recorded_cv_std=exp.metrics_std.get(metric),
        excluded_columns=state.excluded_columns(),
        data_file=state.dataset.filename,
    )


def run_save_model(state: RunState, ctx: ToolContext, final_eval_output_id: str):
    """Save the pipeline the final evaluation just refit (skops) and its model card. Deterministic; no LLM."""
    return call_tool(ctx, PRINCIPAL_SPEC, "save_final_model", final_eval_output_id=final_eval_output_id)


def run_final_evaluation(state: RunState, ctx: ToolContext):
    """The Principal's single call of ``final_holdout_evaluation``, on the model the leaderboard selected.

    Refuses without the Critic's sign-off (the tool enforces it too, with ``require_critic_signoff=True``)."""
    if not state.critic_signoff:
        raise PermissionError("The Critic has not signed off; the final evaluation is blocked.")
    return call_tool(
        ctx,
        PRINCIPAL_SPEC,
        "final_holdout_evaluation",
        cv_ref=selected_ref(state),
        require_critic_signoff=True,
    )


class ReportNarrative(BaseModel):
    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(
        max_length=1600,
        description="3-5 short sentences (under 700 characters) for a business reader. Numbers only as {{ref:<output_id>.<path>}}.",
    )
    limitations: str = Field("", max_length=500, description="Caveats. Numbers only as placeholders.")
    next_steps: list[str] = Field(default_factory=list, max_length=4)


def _last(ctx: ToolContext, state: RunState, tool: str) -> tuple[str, dict] | None:
    for r in reversed(state.tool_calls):
        if r.tool == tool and r.ok:
            return r.output_id, load_tool_output(ctx, r.output_id)
    return None


def report_facts(state: RunState, ctx: ToolContext) -> list[tuple[str, str, Any]]:
    """(label, placeholder, value) for the facts the executive summary may cite. Values are for the writer's
    understanding only; the report shows what the placeholder resolves to."""
    if state.is_clustering:
        return cluster_facts(state, ctx)
    facts: list[tuple[str, str, Any]] = []

    def add(label: str, tool: str, path: str, getter) -> None:
        got = _last(ctx, state, tool)
        if got is None:
            return
        oid, out = got
        try:
            facts.append((label, f"{{{{ref:{oid}.{path}}}}}", getter(out)))
        except (KeyError, IndexError, TypeError):
            return

    add("selected model family", "leaderboard", "selected_family", lambda o: o["selected_family"])
    add("primary metric", "final_holdout_evaluation", "metric", lambda o: o["metric"])
    add(
        "cross-validated score (train)",
        "final_holdout_evaluation",
        "cv_mean",
        lambda o: round(o["cv_mean"], 4),
    )
    add("fold standard deviation", "final_holdout_evaluation", "cv_std", lambda o: round(o["cv_std"], 4))
    add("held-out test score", "final_holdout_evaluation", "test_score", lambda o: round(o["test_score"], 4))
    add("test minus CV", "final_holdout_evaluation", "delta", lambda o: round(o["delta"], 4))
    add("test within CV noise", "final_holdout_evaluation", "within_cv_noise", lambda o: o["within_cv_noise"])
    add("training rows", "final_holdout_evaluation", "n_train", lambda o: o["n_train"])
    add("held-out rows", "final_holdout_evaluation", "n_test", lambda o: o["n_test"])
    add("dummy baseline score (CV)", "leaderboard", "dummy_mean", lambda o: round(o["dummy_mean"], 4))
    add(
        "margin over dummy",
        "leaderboard",
        "best_margin_over_dummy",
        lambda o: round(o["best_margin_over_dummy"], 4),
    )
    add("overfit severity of the chosen model", "overfit_gap", "severity", lambda o: o["severity"])
    add("most important feature", "shap_global", "top_feature", lambda o: o["top_feature"])
    add(
        "share of importance, top feature (use |pct)",
        "shap_global",
        "features[0].share|pct",
        lambda o: round(o["features"][0]["share"], 4),
    )
    add(
        "share of importance, top three features (use |pct)",
        "shap_global",
        "top3_share|pct",
        lambda o: round(o["top3_share"], 4),
    )
    # the user's own targets, from threshold_analysis on the selected model (met or not, at which threshold)
    assert ctx.paths is not None
    for g in goal_target_status(state, ctx.paths):
        if g.output_id is None:
            continue
        oid, lab = g.output_id, g.label.replace("≥", "at least")
        fmt = "round2" if g.metric == "f1" else "pct"
        facts.append(
            (f"goal '{lab}': the target value", f"{{{{ref:{oid}.target_value|{fmt}}}}}", g.min_value)
        )
        facts.append((f"goal '{lab}' met (true/false)", f"{{{{ref:{oid}.target_met}}}}", g.status == "met"))
        facts.append(
            (
                f"goal '{lab}': suggested threshold",
                f"{{{{ref:{oid}.recommended.threshold|round2}}}}",
                g.threshold,
            )
        )
        facts.append(
            (f"goal '{lab}': recall there (use |pct)", f"{{{{ref:{oid}.recommended.recall|pct}}}}", g.recall)
        )
        facts.append(
            (
                f"goal '{lab}': precision there (use |pct)",
                f"{{{{ref:{oid}.recommended.precision|pct}}}}",
                g.precision,
            )
        )
    return facts


def fallback_narrative(state: RunState, ctx: ToolContext) -> ReportNarrative:
    """Deterministic executive summary (placeholders only) used when the Principal's LLM turn fails."""
    if state.is_clustering:
        return ReportNarrative(executive_summary=cluster_fallback_summary(state, ctx))
    f = {label: ph for label, ph, _ in report_facts(state, ctx)}
    need = ("selected model family", "primary metric", "cross-validated score (train)", "held-out test score")
    if not all(k in f for k in need):
        return ReportNarrative(executive_summary="The run finished; see the sections below for the results.")
    thresholded = any(r.tool == "threshold_analysis" and r.ok for r in state.tool_calls)
    return ReportNarrative(
        limitations=THRESHOLD_SOURCE if thresholded else "",
        executive_summary=(
            f"The selected model is {f['selected model family']}, scored by {f['primary metric']}. Cross-validation on "
            f"the training split gave {f['cross-validated score (train)']}; on the held-out test split, used once, it "
            f"scored {f['held-out test score']}."
        ),
    )


def decisions_text(state: RunState) -> str:
    """The Principal's recorded Decisions with their rationales (placeholders left unresolved, so the writer can
    copy one verbatim when it needs the number)."""
    if not state.decisions:
        return "none"
    return "\n".join(
        f"- {d.id} {d.action} {d.column or ''} [{d.status}]: {d.rationale}".replace("  ", " ")
        for d in state.decisions
    )


def narrative_task(state: RunState, ctx: ToolContext) -> str:
    if state.is_clustering:
        return cluster_narrative_task(state, ctx, decisions_text(state))
    facts = report_facts(state, ctx)
    lines = "\n".join(f"- {label}: {ph}   (currently: {value})" for label, ph, value in facts)
    excl = state.excluded_columns()
    return (
        f"Write the executive summary of the report. Goal: {state.goal.text}. Target {state.dataset.target} "
        f"({state.dataset.task_type}). Columns excluded from modeling: {excl or 'none'} (plain text is fine). "
        f"Critic sign-off: {state.critic_signoff}.\n"
        f"Decisions recorded for this run, with the reasons given at the time (use them to say WHY a column was "
        f"excluded; never claim a reason is missing when one is listed):\n{decisions_text(state)}\n"
        f"Facts you may cite (copy the placeholder exactly; code fills the value):\n{lines}\n"
        f"{THRESHOLD_RULE}\n"
        "Cover: what was predicted and how well (CV vs held-out test), what was excluded and why, what drives the "
        "predictions, whether each target the user stated was met (from the goal facts, if listed), and the main "
        "caveat. Put caveats in `limitations` and 1-3 suggestions in `next_steps`. "
        "Submit with submit_report_text."
    )


def write_report_narrative(
    runtime: AgentRuntime, state: RunState, ctx: ToolContext
) -> tuple[TurnResult, ReportNarrative | None]:
    """The Principal fills the report template's prose. One LLM turn, no tools."""
    if ctx.paths is None:
        raise ValueError("The report needs a persisted run.")
    resolver = RefResolver(ctx.paths, state)

    def validate(n: ReportNarrative) -> list[str]:
        names = run_names(state, ctx)
        if state.is_clustering:
            names += category_values(profile_of(ctx, state)) + [s.name for s in state.segments]
        problems = prose_problems(n.executive_summary, "executive_summary", resolver, names)
        if n.executive_summary.count("{{ref:") < 2:
            problems.append("executive_summary must cite at least two results as {{ref:...}} placeholders")
        problems += prose_problems(n.limitations, "limitations", resolver, names) if n.limitations else []
        for i, t in enumerate(n.next_steps):
            problems += prose_problems(t, f"next_steps[{i}]", resolver, names)
            problems += threshold_source_problems(t, f"next_steps[{i}]")
        if state.is_clustering:
            texts = [n.executive_summary, n.limitations or "", *n.next_steps]
            problems += unapplied_treatment_problems(" ".join(texts), "report text")
        for where, text in (("executive_summary", n.executive_summary), ("limitations", n.limitations or "")):
            problems += missing_check_problems(text, where, state)
            problems += threshold_source_problems(text, where)
        return problems

    submission = Submission(
        name="submit_report_text",
        model=ReportNarrative,
        description="Submit the executive summary, limitations and next steps. Call once.",
        validate=validate,
    )
    res = runtime.run_turn(
        PRINCIPAL_SPEC,
        step="report",
        task=narrative_task(state, ctx),
        ctx=ctx,
        submission=submission,
        tools=(),
    )
    return res, (res.submitted if res.ok else None)
