"""LangGraph orchestration of a run (ARCHITECTURE.md sections 2 and 4).

Pipeline::

    intake -> principal_plan -> data_auditor (profile, quality) -> principal_review
           -> feature_engineer -> model_builder (modeling, tuning) -> explainer -> critic
           -> ( reopen ONE step | final_evaluation ) -> report -> finish

How a step is tried, timed out, retried, replaced by a fallback, skipped or stopped is set per step in
``config/orchestrator.yaml`` and applied by ``agents/orchestrator.py``; the playbooks that apply to the run
are chosen by their triggers and added to each agent's task by the runtime.

``route(state)`` is a PURE function of the RunState (plan step status, dependencies, attempts and budgets): no
LLM, no keyword heuristics. It is the only thing deciding which node runs next; the graph just follows it. The
Critic "reopens" a step simply by resetting statuses in the plan, so routing needs no special case: the same
function sends the run back to the reopened step and forward again.

Budgets enforced here (``config/limits.yaml``, snapshotted in ``RunState.limits``; per-step attempts may be
overridden in ``RunState.orchestrator``): graph steps per run, attempts per plan step, LLM requests per run, reopens per run (``max_reopens``).

Deviation from the architecture sketch: the LangGraph state is ``{"run": RunState}`` (one shared object),
not the RunState fields themselves. Tools mutate and persist the RunState in place (outputs, ToolCallRecords,
``state.json``), and LangGraph rebuilds a Pydantic state schema per node, which would silently detach the
tools' object from the graph's. Nodes return the same object, so routing and tools always see one RunState.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import polars as pl
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from dsagent.agents.auditor import run_audit_step
from dsagent.agents.autopilot import AutopilotRuntime
from dsagent.agents.clustering import run_cluster_step, run_segment_step
from dsagent.agents.common import call_tool, drop_findings_by, reopen_note
from dsagent.agents.critic import CRITIC_SPEC, failed_critical, run_critique_step
from dsagent.agents.explainer import explain_by_permutation, run_explain_step
from dsagent.agents.feature_engineer import run_feature_step, use_baseline_spec
from dsagent.agents.model_builder import keep_untuned_model, run_modeling_step, run_tuning_step
from dsagent.agents.orchestrator import Orchestrator, ensure_facts, record
from dsagent.agents.principal import (
    PRINCIPAL_SPEC,
    draft_to_plan,
    fallback_narrative,
    plan_run,
    review_findings,
    run_export,
    run_final_evaluation,
    run_save_model,
    write_report_narrative,
)
from dsagent.agents.runtime import AgentRuntime, TurnResult
from dsagent.agents.tracing import Tracer
from dsagent.core.config import OrchestratorConfig, RunLimits, load_orchestrator
from dsagent.core.context import ToolContext
from dsagent.core.metrics import get_metric
from dsagent.core.outputs import TOOL_REGISTRY
from dsagent.core.paths import RunPaths
from dsagent.core.plan import (
    CRITIC,
    DATA_AUDITOR,
    EXPLAINER,
    FEATURE_ENGINEER,
    MODEL_BUILDER,
    PRINCIPAL,
    STEP_OWNER,
    reopen_chain,
)
from dsagent.core.playbooks import Playbook, validate_playbooks
from dsagent.core.refs import RefError, RefResolver
from dsagent.core.review import apply_review, needs_review, review_payload
from dsagent.core.run import set_target_and_split, start_run
from dsagent.core.splitting import save_unsplit
from dsagent.core.state import (
    EvidenceRef,
    HumanReview,
    PlanStep,
    Reopen,
    ReviewAction,
    RunState,
    RunWarning,
    StepKind,
    load_state,
    save_state,
    utcnow,
)
from dsagent.llm import LLMAdapter, load_llm_config
from dsagent.tools.policy import apply_policy_exclusions
from dsagent.tools.profiling import ProfileDatasetInput, profile_dataset
from dsagent.tools.reporting import ReportError

logger = logging.getLogger("dsagent.agents.graph")

Route = Literal[
    "principal_plan",
    "data_auditor",
    "principal_review",
    "human_review",
    "feature_engineer",
    "model_builder",
    "explainer",
    "critic",
    "final_evaluation",
    "report",
    "stop",
]
IMPLEMENTED_AGENTS: frozenset[str] = frozenset(
    {PRINCIPAL, DATA_AUDITOR, FEATURE_ENGINEER, MODEL_BUILDER, EXPLAINER, CRITIC}
)
REVIEW_KINDS: frozenset[StepKind] = frozenset(
    {StepKind.quality}
)  # steps whose findings the Principal reviews
NODE_FOR_KIND: dict[StepKind, str] = {
    StepKind.profile: "data_auditor",
    StepKind.quality: "data_auditor",
    StepKind.features: "feature_engineer",
    StepKind.cluster: "model_builder",
    StepKind.modeling: "model_builder",
    StepKind.tuning: "model_builder",
    StepKind.explain: "explainer",
    StepKind.critique: "critic",
    StepKind.final_evaluation: "final_evaluation",
    StepKind.report: "report",
}


# ======================================================================================================
# routing: pure functions of RunState
# ======================================================================================================
def next_runnable_step(state: RunState) -> PlanStep | None:
    """First step (in plan order) that is pending/reopened, has all dependencies done and attempts left."""
    if state.plan is None:
        return None
    status = {s.id: s.status for s in state.plan.steps}
    for s in state.plan.steps:
        if (
            s.status in ("pending", "reopened")
            and s.attempts < state.orchestrator.max_attempts(s.kind.value, state.limits)
            and all(status.get(d) in ("done", "skipped") for d in s.depends_on)
        ):
            return s
    return None


def pending_reviews(state: RunState) -> list[PlanStep]:
    """Finished steps whose findings the Principal has not reviewed yet."""
    if state.plan is None:
        return []
    return [
        s
        for s in state.plan.steps
        if s.kind in REVIEW_KINDS and s.status == "done" and s.id not in state.reviewed_steps
    ]


def budget_exhausted(state: RunState) -> str | None:
    lim = state.limits.agents
    if state.graph_steps >= lim.max_graph_steps:
        return f"graph step budget reached ({lim.max_graph_steps})"
    used = int((state.llm_usage or {}).get("requests", 0))
    if used >= lim.max_llm_requests_per_run:
        return f"LLM request budget reached ({lim.max_llm_requests_per_run})"
    return None


def route(state: RunState, implemented: Collection[str] = IMPLEMENTED_AGENTS) -> Route:
    """Which node runs next. Pure: depends only on the RunState (and which agents exist)."""
    if state.stop_reason is not None or budget_exhausted(state):
        return "stop"
    if state.plan is None:
        return "principal_plan"
    if state.plan.questions and state.dataset.target is None and not state.is_clustering:
        return "stop"  # blocked on the user: the target is still unknown
    if pending_reviews(state):
        return "principal_review"
    if needs_review(state):
        return "human_review"  # "review decisions" runs pause here until a person approves
    step = next_runnable_step(state)
    if step is None or step.agent not in implemented:
        return "stop"
    node = NODE_FOR_KIND.get(step.kind)
    if node == "final_evaluation" and not state.critic_signoff:
        return "stop"  # a failed critical check (no sign-off) blocks the final evaluation
    return node or "stop"  # type: ignore[return-value]


def describe_stop(state: RunState, implemented: Collection[str] = IMPLEMENTED_AGENTS) -> str:
    """Human-readable reason the graph stopped (what ``route`` saw)."""
    if state.stop_reason:
        return state.stop_reason
    if (why := budget_exhausted(state)) is not None:
        return why
    if state.plan is None:
        return "no plan"
    if state.plan.questions and state.dataset.target is None and not state.is_clustering:
        return "needs user input: " + " | ".join(state.plan.questions)
    if needs_review(state):
        return "awaiting human review of the decisions"
    failed = [s for s in state.plan.steps if s.status == "failed"]
    if failed:
        return "step failed: " + ", ".join(f"{s.id} ({s.kind.value})" for s in failed)
    step = next_runnable_step(state)
    if step is not None and step.agent not in implemented:
        return (
            f"next step {step.id} ({step.kind.value}) belongs to {step.agent}, which is not implemented yet"
        )
    if step is not None and step.kind == StepKind.final_evaluation and not state.critic_signoff:
        return "the final evaluation is blocked: the Critic has not signed off"
    exhausted = [s for s in state.plan.steps if s.status in ("pending", "reopened")]
    if exhausted and step is None:
        return "attempts used up for: " + ", ".join(f"{s.id} ({s.kind.value})" for s in exhausted)
    return "all runnable steps are done" if step is None else "stopped"


# ======================================================================================================
# dependencies shared by the nodes
# ======================================================================================================
@dataclass
class RunDeps:
    llm: LLMAdapter
    tracer: Tracer
    runtime: AgentRuntime
    runs_root: Path
    raw_df: pl.DataFrame | None  # loaded frame, only until the split exists; never shown to an agent
    dataset_summary: str = ""
    playbooks: list[Playbook] = field(default_factory=list)
    sleep: Callable[[float], None] = time.sleep  # backoff between retries (tests pass a fake)
    _train: ToolContext | None = None
    _pre: ToolContext | None = None

    def ctx_for(self, state: RunState, agent: str) -> ToolContext:
        """Train-split context once a split exists (clustering: the saved frame, there is no split); before
        that a schema-level pre-split context."""
        if state.dataset.split is not None or state.dataset.unsplit_sha256 is not None:
            if self._train is None:
                self._train = ToolContext.from_run(state, self.runs_root, agent=agent)
            self._train.agent = agent
            return self._train
        if self._pre is None:
            assert self.raw_df is not None, "no data loaded"
            self._pre = ToolContext(
                df=self.raw_df,
                scope="pre_split",
                time_column=state.dataset.time_column,
                seed=state.limits.seed,
                limits=state.limits,
                agent=agent,
                state=state,
                paths=RunPaths.for_run(state.run_id, self.runs_root).ensure(),
                columns=list(state.dataset.columns),
            )
        self._pre.agent = agent
        return self._pre

    def bind(self, state: RunState) -> None:
        """Point the runtime and cached contexts at ``state``. A resumed graph (after a human review, possibly
        in a new process) hands the nodes a RunState rebuilt from the checkpoint, not the original object."""
        if self.runtime.state is not state:
            self.runtime.state = state
            for ctx in (self._train, self._pre):
                if ctx is not None:
                    ctx.state = state

    def finish_unsplit(self, state: RunState) -> None:
        """Clustering: no target, so no held-out split; every loaded row is development data."""
        assert self.raw_df is not None
        save_unsplit(state, self.raw_df, runs_root=self.runs_root)
        self.raw_df, self._pre = None, None

    def finish_split(self, state: RunState, target: str) -> None:
        assert self.raw_df is not None
        set_target_and_split(state, self.raw_df, target, runs_root=self.runs_root)
        self.raw_df, self._pre = None, None  # from here on only the train split is used


# ======================================================================================================
# nodes
# ======================================================================================================
class GraphState(TypedDict):
    run: RunState  # the one shared, mutable RunState (see the module docstring)


def _warn(state: RunState, code: str, message: str, source: str) -> None:
    state.warnings.append(RunWarning(code=code, message=message, source=source))
    logger.warning("%s: %s", code, message)


def reopen_reason_text(state: RunState, step: PlanStep, ctx: ToolContext) -> str | None:
    """The task note (Critic's reason with placeholders resolved, plus its evidence refs) when ``step`` is a step
    the Critic reopened and has not finished again. Every reopen resets the step to attempts=0 and a Reopen
    record exists only after the first pass, so any unfinished run of such a step is the rerun (this also covers
    a second attempt after a failed one)."""
    hit = next((r for r in reversed(state.reopens) if r.step_id == step.id), None)
    if hit is None or step.status == "done" or ctx.paths is None:
        return None
    try:
        reason = RefResolver(ctx.paths, state).resolve(hit.reason)
    except RefError:
        reason = hit.reason
    return reopen_note(reason, hit.evidence)


def apply_reopen(
    state: RunState, kind: StepKind, reason: str, evidence: list[EvidenceRef] | None = None
) -> list[PlanStep]:
    """Send ``kind`` back: that step becomes ``reopened``, everything after it ``pending`` again; findings of
    the agents that will redo the work are dropped; the sign-off is withdrawn. Returns the affected steps."""
    assert state.plan is not None
    affected = reopen_chain(state.plan, kind)
    target = next(s for s in state.plan.steps if s.kind == kind)
    for s in affected:
        s.status = "reopened" if s.id == target.id else "pending"
        s.attempts = 0
    drop_findings_by(state, {STEP_OWNER[s.kind] for s in affected})
    if any(s.kind in (StepKind.cluster, StepKind.explain) for s in affected):
        state.segments = []
    state.critic_signoff = False
    state.reopens.append(
        Reopen(
            step_id=target.id,
            kind=kind,
            reason=reason,
            evidence=evidence or [],
            tool_call_index=len(state.tool_calls),
        )
    )
    state.plan.notes.append(f"The Critic reopened '{kind.value}' (step {target.id}).")
    return affected


def build_graph(deps: RunDeps, implemented: Collection[str] = IMPLEMENTED_AGENTS, checkpointer: Any = None):
    """Compile the graph. Each node returns ``{"run": state}`` (the one shared RunState). A ``checkpointer`` is
    needed only for runs that pause for a human review (``interrupt`` / resume)."""

    def node(name: str, fn: Callable[[RunState], None]) -> Callable[[GraphState], dict[str, Any]]:
        def wrapped(gs: GraphState) -> dict[str, Any]:
            state = gs["run"]
            deps.bind(state)
            t0 = time.perf_counter()
            state.graph_steps += 1
            deps.tracer.event("node_start", node=name)  # lets a UI show which agent is working right now
            try:
                fn(state)
            finally:
                deps.tracer.event("node", node=name, seconds=round(time.perf_counter() - t0, 2))
                save_state(state, deps.runs_root)
            return {"run": state}

        return wrapped

    orch = Orchestrator(
        runtime=lambda: deps.runtime,
        autopilot=lambda: AutopilotRuntime(deps.llm, deps.runtime.state, deps.tracer, deps.playbooks),
        tracer=deps.tracer,
        sleep=deps.sleep,
    )

    def current_step(state: RunState, kinds: Collection[StepKind]) -> PlanStep:
        # the router only sends us to a node when its step is runnable
        s = next_runnable_step(state)
        assert s is not None and s.kind in kinds, f"router sent us to the wrong node for {s}"
        return s

    def reopen_note_for(state: RunState, step: PlanStep, ctx: ToolContext, agent: str) -> str | None:
        """The Critic's reopen note for ``step`` (None unless it was reopened), recorded in the trace."""
        note = reopen_reason_text(state, step, ctx)
        if note:
            deps.tracer.event("reopen_context", agent=agent, step=step.id, note=note.strip())
        return note

    # ---- intake: split (when the target is known) and a tool-made dataset summary ----
    def intake(state: RunState) -> None:
        if state.is_clustering:
            deps.finish_unsplit(state)
        elif state.goal.target:
            deps.finish_split(state, state.goal.target)
        ctx = deps.ctx_for(state, "intake")
        out = profile_dataset(ctx, ProfileDatasetInput(top_k=3))
        deps.dataset_summary = out.summary
        if ctx.scope != "pre_split":
            ensure_facts(state, ctx)  # what the playbook triggers look at

    # ---- principal: plan ----
    def principal_plan(state: RunState) -> None:
        holder: dict[str, Any] = {}

        def run(runtime: AgentRuntime) -> TurnResult:
            ctx = deps.ctx_for(state, PRINCIPAL)
            res, holder["draft"] = plan_run(runtime, state, ctx, ctx.df, deps.dataset_summary)
            return res

        if not orch.turn(state, "plan", PRINCIPAL, run).ok:
            return  # the policy has set the stop reason
        draft = holder["draft"]
        plan = draft_to_plan(draft, clustering=state.is_clustering)
        if state.is_clustering:
            state.plan = plan
            return
        target = state.goal.target or draft.target
        if state.goal.metric is None:
            state.goal.metric = draft.metric
        state.plan = plan
        if target is not None and state.dataset.split is None:
            deps.finish_split(state, target)
            ensure_facts(state, deps.ctx_for(state, PRINCIPAL))
        task = state.dataset.task_type
        if state.goal.metric and task is not None:
            try:
                get_metric(state.goal.metric, task)
            except KeyError as exc:
                plan.notes.append(f"Metric {state.goal.metric!r} was dropped: {exc.args[0]}")
                _warn(state, "METRIC_INVALID", str(exc.args[0]), "principal")
                state.goal.metric = None

    # ---- data auditor: one profile / quality step ----
    def data_auditor(state: RunState) -> None:
        step = current_step(state, {StepKind.profile, StepKind.quality})
        ctx = deps.ctx_for(state, DATA_AUDITOR)
        orch.plan_step(
            state,
            step,
            DATA_AUDITOR,
            lambda rt: run_audit_step(rt, state, step, ctx, deps.dataset_summary, battery=True),
        )

    # ---- principal: review the auditor's findings -> decisions ----
    def policy(state: RunState, ctx: ToolContext) -> None:
        """Deterministic exclusions from tool outputs (leakage, identifiers, constants). Idempotent."""
        assert ctx.paths is not None
        added = apply_policy_exclusions(state, ctx.paths)
        if added:
            deps.tracer.event(
                "policy",
                columns=[p.column for p in added],
                kinds=[p.kind for p in added],
                tools=[p.tool for p in added],
            )

    def principal_review(state: RunState) -> None:
        steps = pending_reviews(state)
        ctx = deps.ctx_for(state, PRINCIPAL)
        policy(state, ctx)  # BEFORE the Principal looks: the guarantee does not depend on its judgement
        res = orch.turn(state, "review", PRINCIPAL, lambda rt: review_findings(rt, state, ctx))
        state.reviewed_steps.extend(s.id for s in steps)  # reviewed once, even if the turn failed (no loops)
        if not res.ok:
            _warn(
                state,
                "REVIEW_FAILED",
                f"The Principal could not record decisions ({res.stop_reason}): {res.error}. "
                "Findings are unreviewed; only the policy exclusions (from tool evidence) apply.",
                PRINCIPAL,
            )

    # ---- a person approves / overrides the decisions ("review decisions" runs only) ----
    def human_review(state: RunState) -> None:
        """Pause (LangGraph ``interrupt``) with the proposed decisions; resume with the person's answers.

        The checkpoint written before this node is durable (SQLite in the run folder), so the pause survives a
        server restart: ``resume_agents`` rebuilds the graph and continues here with the answers."""
        ctx = deps.ctx_for(state, PRINCIPAL)
        policy(state, ctx)  # the reviewer sees the complete list, policy exclusions included
        if state.human_review is None or state.human_review.status != "pending":
            state.human_review = HumanReview(
                requested_at=utcnow(), decision_ids=[d.id for d in state.decisions]
            )
        resolver = RefResolver(ctx.paths, state) if ctx.paths is not None else None
        payload = review_payload(state, resolver.resolve if resolver else None)
        deps.tracer.event("awaiting_review", n_decisions=len(payload["items"]))
        save_state(state, deps.runs_root)
        answer = interrupt(payload)  # first pass: raises and the run pauses; on resume: the person's answers
        actions = [ReviewAction.model_validate(a) for a in (answer or {}).get("actions", [])]
        added = apply_review(state, actions)
        deps.tracer.event(
            "human_review",
            approved=sum(1 for a in actions if a.action == "approve"),
            overridden=[d.column for d in added],
        )
        if added and state.plan is not None:
            state.plan.notes.append(
                "A reviewer overrode: " + ", ".join(f"{d.action} {d.column}" for d in added) + "."
            )

    # ---- feature engineer ----
    def feature_engineer(state: RunState) -> None:
        step = current_step(state, {StepKind.features})
        ctx = deps.ctx_for(state, FEATURE_ENGINEER)
        policy(state, ctx)  # safety net: also holds if the review step never ran
        reason = reopen_note_for(state, step, ctx, FEATURE_ENGINEER)

        def baseline_features() -> TurnResult:  # the plain baseline spec is always a valid feature set
            use_baseline_spec(state)
            _warn(
                state,
                "FEATURE_FALLBACK_BASELINE",
                "The Feature Engineer could not finish; the plain baseline feature spec is used.",
                FEATURE_ENGINEER,
            )
            return TurnResult(ok=True, stop_reason="submitted")

        orch.plan_step(
            state,
            step,
            FEATURE_ENGINEER,
            lambda rt: run_feature_step(rt, state, step, ctx, reason),
            {"baseline_features": baseline_features},
        )

    # ---- model builder: modeling, then tuning ----
    def model_builder(state: RunState) -> None:
        step = current_step(state, {StepKind.cluster, StepKind.modeling, StepKind.tuning})
        ctx = deps.ctx_for(state, MODEL_BUILDER)
        runner = {StepKind.cluster: run_cluster_step, StepKind.modeling: run_modeling_step}.get(
            step.kind, run_tuning_step
        )
        note = reopen_note_for(state, step, ctx, MODEL_BUILDER) if step.kind != StepKind.tuning else None
        local = (
            {"untuned_model": lambda: keep_untuned_model(state, ctx)} if step.kind == StepKind.tuning else {}
        )
        orch.plan_step(
            state,
            step,
            MODEL_BUILDER,
            (lambda rt: runner(rt, state, step, ctx, note)) if note else (lambda rt: runner(rt, state, step, ctx)),
            local,
        )

    # ---- explainer ----
    def explainer(state: RunState) -> None:
        step = current_step(state, {StepKind.explain})
        ctx = deps.ctx_for(state, EXPLAINER)
        runner = run_segment_step if state.is_clustering else run_explain_step
        local = (
            {}
            if state.is_clustering
            else {"permutation_importance": lambda: explain_by_permutation(state, ctx)}
        )
        note = reopen_note_for(state, step, ctx, EXPLAINER)
        orch.plan_step(state, step, EXPLAINER, lambda rt: runner(rt, state, step, ctx, note), local)

    # ---- critic: checklists, then the verdict (sign off | reopen one step | block) ----
    def critic(state: RunState) -> None:
        step = current_step(state, {StepKind.critique})
        ctx = deps.ctx_for(state, CRITIC)
        holder: dict[str, Any] = {}

        def run(runtime: AgentRuntime) -> TurnResult:
            res, verdict, results = run_critique_step(runtime, state, step, ctx)
            holder["verdict"], holder["results"] = verdict, results
            return res

        res = orch.plan_step(state, step, CRITIC, run)
        verdict = holder.get("verdict")
        if not res.ok or verdict is None:
            return
        if verdict.verdict == "sign_off":
            state.critic_signoff = True
        elif verdict.verdict == "reopen":
            kind = StepKind(verdict.reopen_step)
            evidence = list(
                {(e.output_id, e.field): e for f in verdict.findings for e in f.evidence}.values()
            )
            apply_reopen(state, kind, verdict.reason, evidence)
            deps.tracer.event(
                "reopen",
                agent=CRITIC,
                step=kind.value,
                reason=verdict.reason,
                evidence=[f"{e.output_id}.{e.field}" for e in evidence],
            )
        else:  # block
            step.status = "failed"
            ids = failed_critical(holder["results"])
            state.stop_reason = (
                f"The Critic blocked the final evaluation (failed critical checks: {', '.join(ids)})."
            )
            _warn(state, "CRITIC_BLOCKED", state.stop_reason, CRITIC)

    # ---- final evaluation: ONE call, by the Principal, after sign-off ----
    def final_evaluation(state: RunState) -> None:
        step = current_step(state, {StepKind.final_evaluation})
        ctx = deps.ctx_for(state, PRINCIPAL)

        def extra(code: str, what: str, call: Callable[[], Any]) -> None:
            """Saving the model and exporting code are extras: they never undo a finished evaluation."""
            try:
                call()
            except Exception as exc:  # noqa: BLE001
                logger.exception("%s", what)
                _warn(state, code, f"{what}: {exc}"[:300], PRINCIPAL)
                record(
                    state, deps.tracer, "skip", "final_evaluation", agent=PRINCIPAL, step_id=step.id,
                    action=what, reason=f"{type(exc).__name__}: {exc}", warn=False,
                )  # fmt: skip

        def run(_: AgentRuntime) -> TurnResult:
            fe = run_final_evaluation(state, ctx)
            call_tool(ctx, CRITIC_SPEC, "leakage_checklist", stage="after_final")
            extra(
                "MODEL_SAVE_FAILED",
                "the final model could not be saved",
                lambda: run_save_model(state, ctx, fe.output_id or ""),
            )
            extra("EXPORT_FAILED", "pipeline.py could not be generated", lambda: run_export(state, ctx))
            return TurnResult(ok=True, stop_reason="submitted")

        # the policy never retries this step: the test split may already be burned
        orch.plan_step(state, step, PRINCIPAL, run)

    # ---- report: the Principal fills the template ----
    def report(state: RunState) -> None:
        step = current_step(state, {StepKind.report})
        ctx = deps.ctx_for(state, PRINCIPAL)
        failure: dict[str, str] = {}

        def render(narrative: Any) -> TurnResult:
            try:
                call_tool(ctx, PRINCIPAL_SPEC, "render_report", **narrative.model_dump())
            except ReportError as exc:
                return TurnResult(ok=False, stop_reason="report_error", error=str(exc)[:300])
            return TurnResult(ok=True, stop_reason="submitted")

        def run(runtime: AgentRuntime) -> TurnResult:
            res, narrative = write_report_narrative(runtime, state, ctx)
            out = res if narrative is None else render(narrative)
            if not out.ok:
                failure["why"] = f"{out.stop_reason}: {out.error}"
            return out

        def template_report() -> TurnResult:
            _warn(
                state,
                "REPORT_TEXT_FALLBACK",
                f"The Principal's report text failed ({failure.get('why', 'not attempted')}); "
                "a template summary is used.",
                PRINCIPAL,
            )
            return render(fallback_narrative(state, ctx))

        orch.plan_step(state, step, PRINCIPAL, run, {"template_report": template_report})

    def finish(state: RunState) -> None:
        state.stop_reason = describe_stop(state, implemented)
        if state.plan is None or (state.dataset.split is None and state.dataset.unsplit_sha256 is None):
            return  # nothing to validate yet
        ctx = deps.ctx_for(state, PRINCIPAL)
        try:
            spec = TOOL_REGISTRY["render_validation_doc"]
            spec.fn(ctx, spec.input_model())
        except Exception as exc:  # noqa: BLE001 - the run's results stand without the document
            logger.exception("the model validation document failed")
            _warn(state, "VALIDATION_DOC_FAILED", f"{type(exc).__name__}: {exc}"[:300], PRINCIPAL)

    def router(gs: GraphState) -> str:
        return route(gs["run"], implemented)

    nodes: dict[str, Callable[[RunState], None]] = {
        "principal_plan": principal_plan,
        "data_auditor": data_auditor,
        "principal_review": principal_review,
        "human_review": human_review,
        "feature_engineer": feature_engineer,
        "model_builder": model_builder,
        "explainer": explainer,
        "critic": critic,
        "final_evaluation": final_evaluation,
        "report": report,
    }
    g = StateGraph(GraphState)
    g.add_node("intake", node("intake", intake))
    for name, fn in nodes.items():
        g.add_node(name, node(name, fn))
    g.add_node("finish", node("finish", finish))
    targets = {n: n for n in nodes} | {"stop": "finish"}
    g.add_edge(START, "intake")
    for src in ("intake", *nodes):
        g.add_conditional_edges(src, router, targets)
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


# ======================================================================================================
# durable checkpoints (the human-review pause survives a restart)
# ======================================================================================================
CHECKPOINT_FILE = "checkpoints.sqlite"


def checkpoint_serde():
    """LangGraph's serializer, allowed to rebuild only the RunState and the models / enums it is made of (all
    defined in ``dsagent.core.state``); any other class in a checkpoint is refused."""
    import enum
    import inspect

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from pydantic import BaseModel

    import dsagent.core.state as st

    allowed = [
        (st.__name__, name)
        for name, obj in vars(st).items()
        if inspect.isclass(obj) and obj.__module__ == st.__name__ and issubclass(obj, (BaseModel, enum.Enum))
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


@contextmanager
def open_checkpointer(run_dir: Path) -> Iterator[Any]:
    """A SQLite checkpointer in ``runs/<id>/checkpoints.sqlite`` (closed on exit)."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    run_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(run_dir / CHECKPOINT_FILE), check_same_thread=False)
    try:
        yield SqliteSaver(conn, serde=checkpoint_serde())
    finally:
        conn.close()


# ======================================================================================================
# entry point
# ======================================================================================================
@dataclass
class RunResult:
    state: RunState
    tracer: Tracer
    llm: LLMAdapter
    seconds: float
    paused: bool = False  # waiting for a human review; continue with ``resume_agents``
    review: dict[str, Any] | None = None  # what the reviewer is asked (the interrupt payload)


def make_llm(
    profile: str | None = None,
    *,
    run_id: str | None = None,
    enable_cache: bool | None = None,
    **kw: Any,
) -> LLMAdapter:
    """The run's LLM adapter. ``profile`` (e.g. ``claude_dev``) becomes the default profile for every agent;
    ``None`` uses ``active_profile`` from ``config/llm.yaml``. ``enable_cache=False`` turns the response cache
    off (use it when measuring tokens, time and cost)."""
    cfg = load_llm_config()
    if profile:
        if profile not in cfg.profiles:
            raise ValueError(f"Unknown LLM profile {profile!r}. Known: {sorted(cfg.profiles)}")
        cfg.active_profile = profile
    if cfg.profiles[cfg.active_profile].is_offline_recipe:
        enable_cache, kw = False, {**kw, "completion_fn": _no_llm}
    return LLMAdapter(cfg, run_id=run_id, enable_cache=enable_cache, **kw)


def apply_llm_policy(llm: LLMAdapter, orchestrator: OrchestratorConfig) -> None:
    """``llm.on_provider_failure: stop`` leaves each role its assigned profile only: nothing to switch to.
    It applies to an injected adapter too."""
    if orchestrator.llm.on_provider_failure == "stop":
        llm.config = llm.config.model_copy(update={"fallback_order": []})


def _no_llm(**_: Any) -> Any:
    raise RuntimeError("autopilot never calls an LLM")


def is_autopilot(llm: LLMAdapter) -> bool:
    cfg = llm.config
    return cfg.profiles[cfg.active_profile].is_offline_recipe


def _runtime(llm: LLMAdapter, state: RunState, tracer: Tracer, playbooks: list[Playbook]) -> AgentRuntime:
    cls = AutopilotRuntime if state.mode == "autopilot" else AgentRuntime
    return cls(llm, state, tracer, playbooks)


def run_agents(
    data: str | Path,
    goal: str,
    *,
    target: str | None = None,
    metric: str | None = None,
    time_column: str | None = None,
    profile: str | None = None,
    runs_root: str | Path = "runs",
    run_id: str | None = None,
    auto_approve: bool = True,
    llm: LLMAdapter | None = None,
    limits: RunLimits | None = None,
    implemented: Collection[str] = IMPLEMENTED_AGENTS,
    enable_cache: bool | None = None,
    review_decisions: bool = False,
    task: str | None = None,
    orchestrator: OrchestratorConfig | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunResult:
    """Load the data, then run the graph. ``llm`` lets tests inject an adapter around a scripted
    completion. ``review_decisions=True`` pauses after the Principal's review until a person answers
    (``resume_agents``); the pause is checkpointed to SQLite in the run folder."""
    t0 = time.perf_counter()
    runs_root = Path(runs_root)
    # validated before anything is created: a bad playbook or policy file is an error, never a silent skip
    playbooks = validate_playbooks()
    orchestrator = orchestrator or load_orchestrator()
    state, df = start_run(
        data,
        goal=goal,
        target=target,
        metric=metric,
        time_column=time_column,
        runs_root=runs_root,
        limits=limits,
        run_id=run_id,
        auto_approve=auto_approve,
        task=task,
    )
    state.review_decisions = review_decisions
    state.orchestrator = orchestrator
    llm = llm or make_llm(profile, run_id=state.run_id, enable_cache=enable_cache)
    apply_llm_policy(llm, orchestrator)
    if is_autopilot(llm):
        state.mode = "autopilot"
    tracer = Tracer(RunPaths.for_run(state.run_id, runs_root).trace_jsonl)
    deps = RunDeps(
        llm=llm, tracer=tracer, runtime=_runtime(llm, state, tracer, playbooks), runs_root=runs_root,
        raw_df=df, playbooks=playbooks, sleep=sleep,
    )  # fmt: skip
    if not review_decisions:  # the plain path: no checkpointer at all
        out = build_graph(deps, implemented).invoke({"run": state}, _graph_config(state))
        return _finish(out, llm, tracer, runs_root, t0)
    with open_checkpointer(RunPaths.for_run(state.run_id, runs_root).dir) as saver:
        app = build_graph(deps, implemented, checkpointer=saver)
        out = app.invoke({"run": state}, _graph_config(state), durability="sync")
        return _finish(out, llm, tracer, runs_root, t0)


def resume_agents(
    run_id: str,
    answer: dict[str, Any],
    *,
    runs_root: str | Path = "runs",
    profile: str | None = None,
    llm: LLMAdapter | None = None,
    implemented: Collection[str] = IMPLEMENTED_AGENTS,
    enable_cache: bool | None = None,
) -> RunResult:
    """Continue a run paused for a human review with the person's ``answer`` (``{"actions": [...]}``). Works in
    a new process: the graph state comes from the SQLite checkpoint, LLM accounting continues from the saved
    usage. Validate the answer first (``core.review.validate_actions``); this applies it as given."""
    from dsagent.llm.adapter import UsageSummary

    t0 = time.perf_counter()
    runs_root = Path(runs_root)
    paths = RunPaths.for_run(run_id, runs_root)
    if not (paths.dir / CHECKPOINT_FILE).exists():
        raise ValueError(f"run {run_id} has no checkpoint to resume")
    saved = load_state(run_id, runs_root)
    playbooks = validate_playbooks()
    llm = llm or make_llm(profile, run_id=run_id, enable_cache=enable_cache)
    apply_llm_policy(llm, saved.orchestrator)
    if saved.llm_usage:  # budgets and cost carry on from before the pause
        llm.usage = UsageSummary.model_validate({**saved.llm_usage, "calls": []})
    tracer = Tracer(paths.trace_jsonl)
    deps = RunDeps(
        llm=llm, tracer=tracer, runtime=_runtime(llm, saved, tracer, playbooks), runs_root=runs_root,
        raw_df=None, playbooks=playbooks,
    )  # fmt: skip
    with open_checkpointer(paths.dir) as saver:
        app = build_graph(deps, implemented, checkpointer=saver)
        cfg = _graph_config(saved)
        if not app.get_state(cfg).next:
            raise ValueError(f"run {run_id} is not paused")
        out = app.invoke(Command(resume=answer), cfg, durability="sync")
        return _finish(out, llm, tracer, runs_root, t0)


def _graph_config(state: RunState) -> dict[str, Any]:
    return {
        "recursion_limit": 4 * state.limits.agents.max_graph_steps + 10,
        "configurable": {"thread_id": state.run_id},
    }


def _finish(out: dict[str, Any], llm: LLMAdapter, tracer: Tracer, runs_root: Path, t0: float) -> RunResult:
    final: RunState = out["run"]
    final.llm_usage = llm.usage.model_dump(exclude={"calls"})
    pending = out.get("__interrupt__") or ()
    if pending:
        final.stop_reason = None  # paused, not stopped
        if final.human_review is None or final.human_review.status != "pending":
            final.human_review = HumanReview(
                requested_at=utcnow(), decision_ids=[d.id for d in final.decisions]
            )
    save_state(final, runs_root)
    return RunResult(
        state=final, tracer=tracer, llm=llm, seconds=time.perf_counter() - t0, paused=bool(pending),
        review=pending[0].value if pending else None,
    )  # fmt: skip
