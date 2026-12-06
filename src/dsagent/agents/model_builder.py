"""Model Builder agent: baselines, model-family comparison, tuning evidence, and the model to carry forward.

Two turns, both on TRAIN only (shared seeded folds, CPU, ``n_jobs`` from config):

1. ``modeling``: ``baseline`` (dummy + linear), ``train_cv`` for random forest / LightGBM / XGBoost,
   ``leaderboard`` and ``overfit_gap``.
2. ``tuning`` (when the plan has that step): validation curves for ``n_estimators`` / ``max_depth`` /
   ``num_leaves`` on the best tree family, a small Optuna search (at most ``limits.tuning.agent_max_trials``
   trials in total), then the leaderboard again and the overfit gap of the selected model.

What code (not the prompt) guarantees:

- the FeatureSpec (the Feature Engineer's, with the exclusions applied) and the metric are filled in for every
  tool call; the agent cannot train on another feature set or score with another metric;
- the Optuna budget is enforced by clamping the requested trials;
- the model carried forward is the tool's own pick: best by CV, with the one-standard-error tie-break toward the
  simpler model (``leaderboard.selected_ref``). The agent writes the findings, it does not choose the winner;
- afterwards ``finalize_models`` records every CV result as an ``Experiment`` and sets ``best_experiment_id``.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.common import (
    FindingDraft,
    add_findings,
    call_tool,
    finding_problems,
    load_tool_output,
    run_names,
)
from dsagent.agents.runtime import (
    AgentRuntime,
    AgentSpec,
    Submission,
    ToolArgError,
    TurnResult,
    compact_result,
)
from dsagent.core.context import ToolContext
from dsagent.core.outputs import load_output
from dsagent.core.plan import MODEL_BUILDER
from dsagent.core.playbooks import load_agent_prompt
from dsagent.core.refs import RefResolver
from dsagent.core.state import EvidenceRef, Experiment, PlanStep, RunState
from dsagent.tools.modeling import get_cv
from dsagent.tools.playbooks import PLAYBOOK_TOOLS

logger = logging.getLogger("dsagent.agents.model_builder")

MODEL_TOOLS: tuple[str, ...] = (
    "baseline",
    "train_cv",
    "leaderboard",
    "leaderboard_bar",
    "validation_curve",
    "recommend_from_curve",
    "overfit_gap",
    "optuna_search",
    # diagnostic charts, run in code after the turn (the LLM is never offered them)
    "confusion_matrix_cv",
    "roc_curve",
    "residuals_cv",
    "optuna_plots",
    "learning_curve",
    "threshold_analysis",
    "calibration_check",
)
TREE_FAMILIES = ("lightgbm", "xgboost", "random_forest")

SYSTEM_PROMPT = load_agent_prompt("model_builder")

MODELING_TASK = """STEP modeling. Results of the standard battery are below (baseline = dummy and linear models; \
random forest, LightGBM and XGBoost; leaderboard; overfit check of the selected model). Call submit_modeling \
with 2-4 findings: which family wins and how far it is above the dummy baseline, whether models are within one \
standard error of each other (leaderboard rows[...].within_one_se_of_best), and the overfit severity of the \
selected model (overfit_gap severity)."""

TUNING_TASK = """STEP tuning. Best tree family: {family}. Results of the standard tuning battery are below \
(validation curves for {curves}; an Optuna search of at most {trials} trials; the leaderboard again; the overfit \
check of the selected model). Call submit_tuning with 3-5 SHORT findings (one or two sentences, at most three \
evidence refs each, titles without numbers): the recommended value for each curve (cite \
recommendation.recommended_value of that curve's output and say why: the one-standard-error rule), whether more \
trees or depth help or overfit, what Optuna gained over the untuned model, and the overfit severity. Optuna's \
best score is optimistic (best of several tries); say so."""

DECISION_TASK = """
DECISION CHECKS on the selected model (also in the results below; out-of-fold, train only): \
threshold_analysis (binary: precision / recall / F1 at every threshold; target_kind, target_value, target_met, \
recommended.threshold / .precision / .recall) and calibration_check (brier, ece, verdict). {targets}One of your \
findings MUST cite these outputs as evidence: {goal_ask}and the calibration verdict. Never call a check \
missing or unverified: these tools ran."""

GRIDS = {
    "n_estimators": [25, 50, 100, 200, 400],
    "max_depth": [2, 3, 4, 6, 8],
    "num_leaves": [4, 8, 16, 31, 63],
}


class ModelingReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[FindingDraft] = Field(min_length=1, max_length=5)


MODEL_SPEC = AgentSpec(name=MODEL_BUILDER, allowed_tools=(*MODEL_TOOLS, *PLAYBOOK_TOOLS), system_prompt=SYSTEM_PROMPT)


class ModelGuard:
    """``arg_hook``: fills the selected model into ``overfit_gap`` and clamps the Optuna budget."""

    def __init__(self, state: RunState, ctx: ToolContext, since: int, trial_budget: int) -> None:
        self.state, self.ctx, self.since = state, ctx, since
        self.remaining = trial_budget

    def last_leaderboard(self) -> dict[str, Any] | None:
        for r in reversed(self.state.tool_calls[self.since :]):
            if r.tool == "leaderboard" and r.ok:
                return load_tool_output(self.ctx, r.output_id)
        return None

    def __call__(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "overfit_gap":
            lb = self.last_leaderboard()
            if lb is None:
                raise ToolArgError("run leaderboard first: overfit_gap checks the selected model")
            return {"cv_ref": lb["selected_ref"]}
        if tool == "optuna_search":
            if self.remaining <= 0:
                raise ToolArgError("the Optuna trial budget for this run is used up")
            n = min(int(args.get("n_trials") or self.remaining), self.remaining)
            self.remaining -= n
            return {**args, "n_trials": n}
        return args


def _called(state: RunState, since: int, tool: str) -> int:
    return sum(1 for r in state.tool_calls[since:] if r.tool == tool and r.ok)


def used_trials(state: RunState, ctx: ToolContext) -> int:
    """Optuna trials already spent in the current pass (complete + pruned), from the saved outputs. A pass
    starts at the run's beginning or right after a Critic reopen, so a redone tuning step has a fresh budget."""
    n = 0
    for r in state.tool_calls[state.pass_start() :]:
        if r.tool == "optuna_search" and r.ok:
            o = load_tool_output(ctx, r.output_id)
            n += int(o.get("n_complete", 0)) + int(o.get("n_pruned", 0))
    return n


def _fixed(state: RunState) -> dict[str, Any]:
    fixed: dict[str, Any] = {"spec": state.feature_spec or {}}
    if state.goal.metric:
        fixed["metric"] = state.goal.metric
    return fixed


def _task_header(state: RunState) -> str:
    d = state.dataset
    return (
        f"Goal: {state.goal.text}. Target {d.target} ({d.task_type}); metric {state.goal.metric or 'default'}; "
        f"{d.split.n_train if d.split else '?'} training rows. Feature spec is fixed. "
        f"Excluded columns: {state.excluded_columns() or 'none'}.\n"
    )


def run_decision_checks(state: RunState, ctx: ToolContext, ref: str) -> list[Any]:
    """``threshold_analysis`` (binary: once per user-stated target, else once for the best-F1 threshold) and
    ``calibration_check`` (classification) on the SELECTED model, run in code before the agent writes its
    findings, so the agent interprets real results instead of guessing whether a target was checked."""
    return [call_tool(ctx, MODEL_SPEC, tool, **args) for tool, args in _decision_calls(state, ref)]


def _decision_calls(state: RunState, ref: str) -> list[tuple[str, dict[str, Any]]]:
    task = state.dataset.task_type
    calls: list[tuple[str, dict[str, Any]]] = []
    if task == "binary":
        targets = state.goal.targets()
        calls += [("threshold_analysis", {"cv_ref": ref, f"target_{t.metric}": t.min_value}) for t in targets]
        if not targets:
            calls.append(("threshold_analysis", {"cv_ref": ref, "goal_text": state.goal.text}))
    if task in ("binary", "multiclass"):
        calls.append(("calibration_check", {"cv_ref": ref}))
    return calls


def _ran_on(state: RunState, ctx: ToolContext, tool: str, ref: str) -> bool:
    """Whether ``tool`` already ran on the CV result ``ref`` in the current pass."""
    for r in state.tool_calls[state.pass_start() :]:
        if r.tool == tool and r.ok:
            assert ctx.paths is not None
            if (load_output(ctx.paths, r.output_id).get("input") or {}).get("cv_ref") == ref:
                return True
    return False


def decision_task(state: RunState) -> str:
    if state.dataset.task_type not in ("binary", "multiclass"):
        return ""
    targets = state.goal.targets()
    if state.dataset.task_type == "binary" and targets:
        names = ", ".join(t.label() for t in targets)
        return DECISION_TASK.format(
            targets=f"The user's goal states: {names} (parsed by code). ",
            goal_ask="whether each target is met (target_met) and at which threshold, with the other metric "
            "there (cite recommended.threshold, recommended.recall, recommended.precision), ",
        )
    return DECISION_TASK.format(
        targets="",
        goal_ask="the suggested threshold with its precision and recall (threshold_analysis), "
        if state.dataset.task_type == "binary"
        else "",
    )


def decision_problems(rep: ModelingReport, state: RunState, since: int) -> list[str]:
    """The decision checks that ran in this turn must be cited by at least one finding."""
    cited = {ev.output_id for f in rep.findings for ev in f.evidence}
    problems = []
    for tool, what in (
        ("threshold_analysis", "the goal target / decision threshold"),
        ("calibration_check", "calibration"),
    ):
        ids = [r.output_id for r in state.tool_calls[since:] if r.tool == tool and r.ok]
        if ids and not cited.intersection(ids):
            problems.append(f"write a finding on {what} with {ids[-1]} as evidence (it ran on the selected model)")
    return problems


def modeling_validator(state: RunState, ctx: ToolContext, since: int, resolver: RefResolver):
    names = run_names(state, ctx)

    def validate(rep: ModelingReport) -> list[str]:
        problems = finding_problems(rep.findings, state, resolver, names, ("model",))
        problems += decision_problems(rep, state, since)
        if not _called(state, since, "baseline"):
            problems.append("run baseline first (it scores the dummy and linear models)")
        if not any(r.tool == "train_cv" and r.ok for r in state.tool_calls[since:]):
            problems.append("run train_cv for at least one tree family")
        if not _called(state, since, "leaderboard"):
            problems.append("run leaderboard before submitting")
        if not _called(state, since, "overfit_gap"):
            problems.append("run overfit_gap (after leaderboard) before submitting")
        return problems

    return validate


def tuning_validator(state: RunState, ctx: ToolContext, since: int, resolver: RefResolver):
    names = run_names(state, ctx)

    def validate(rep: ModelingReport) -> list[str]:
        problems = finding_problems(rep.findings, state, resolver, names, ("tuning",))
        problems += decision_problems(rep, state, since)
        if not _called(state, since, "validation_curve"):
            problems.append("run at least one validation_curve")
        # the final leaderboard must come after the last Optuna search so the tuned model is ranked
        tools = [r.tool for r in state.tool_calls[since:] if r.ok]
        if "optuna_search" in tools and ("leaderboard" not in tools[tools.index("optuna_search") :]):
            problems.append("run leaderboard after optuna_search so the tuned model is ranked")
        if not _called(state, since, "leaderboard"):
            problems.append("run leaderboard before submitting")
        if not _called(state, since, "overfit_gap"):
            problems.append("run overfit_gap (after leaderboard) before submitting")
        return problems

    return validate


def best_tree_family(ctx: ToolContext, state: RunState) -> str:
    """The tree family with the best CV mean on the latest leaderboard (deterministic, from tool output)."""
    for r in reversed(state.tool_calls):
        if r.tool == "leaderboard" and r.ok:
            o = load_tool_output(ctx, r.output_id)
            for row in o["rows"]:  # already best first
                if row["family"] in TREE_FAMILIES:
                    return row["family"]
    return "lightgbm"


def _show(outs: list[Any]) -> str:
    """The tool results the agent interprets: compact JSON per output (id, summary, key fields), capped."""
    cap = 4 * 600
    return "\n".join(compact_result(o, max_chars=cap) for o in outs)


def run_modeling_step(
    runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext, reason: str | None = None
) -> TurnResult:
    """The standard comparison battery runs in code (as the Model Builder); the agent interprets it in ONE
    request. (Live runs showed the model calls tools one per reply, so a code-driven battery is several times
    cheaper in tokens and time for the same tool calls.)"""
    if ctx.paths is None:
        raise ValueError("The Model Builder needs a persisted run.")
    if state.feature_spec is None:
        raise ValueError("No FeatureSpec: the features step must finish before modeling.")
    ctx.cache.pop("cv_registry", None)  # a reopened modeling step starts from a clean slate
    state.experiments, state.best_experiment_id = [], None
    since = len(state.tool_calls)
    fixed = _fixed(state)
    outs: list[Any] = [call_tool(ctx, MODEL_SPEC, "baseline", **fixed)]
    for family in ("random_forest", "lightgbm", "xgboost"):
        outs.append(call_tool(ctx, MODEL_SPEC, "train_cv", family=family, **fixed))
    outs.append(call_tool(ctx, MODEL_SPEC, "leaderboard"))
    guard = ModelGuard(state, ctx, since, 0)
    gap_args = guard("overfit_gap", {})
    outs.append(call_tool(ctx, MODEL_SPEC, "overfit_gap", **gap_args))
    # the last Model Builder turn checks the user's targets on the selected model (the tuning turn, if planned)
    final_turn = not (state.plan and any(s.kind.value == "tuning" for s in state.plan.steps))
    task = MODELING_TASK
    if final_turn:
        outs += run_decision_checks(state, ctx, gap_args["cv_ref"])
        task += decision_task(state)
    resolver = RefResolver(ctx.paths, state)
    submission = Submission(
        name="submit_modeling",
        model=ModelingReport,
        description="Submit the modeling findings. Call once.",
        validate=modeling_validator(state, ctx, since, resolver),
    )
    res = runtime.run_turn(
        MODEL_SPEC,
        step=step.id,
        task=_task_header(state) + task + (reason or "") + "\nResults:\n" + _show(outs),
        ctx=ctx,
        submission=submission,
        tools=(),
    )
    if res.ok:
        add_findings(state, MODEL_BUILDER, res.submitted.findings, "model")
        finalize_models(state, ctx)
        if final_turn:
            run_diagnostics(state, ctx)  # no tuning step will follow
    return res


def run_tuning_step(runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext) -> TurnResult:
    """Validation curves, a small Optuna search (trial budget clamped by ``ModelGuard``), the final leaderboard
    and the overfit gap run in code; the agent interprets them in ONE request."""
    if ctx.paths is None:
        raise ValueError("The Model Builder needs a persisted run.")
    family = best_tree_family(ctx, state)
    params = ["n_estimators", "max_depth"] + (["num_leaves"] if family == "lightgbm" else [])
    since = len(state.tool_calls)
    budget = max(0, state.limits.tuning.agent_max_trials - used_trials(state, ctx))
    fixed = _fixed(state)
    guard = ModelGuard(state, ctx, since, budget)
    outs: list[Any] = []
    for param in params:
        extra = {"params": {"num_leaves": 127}} if (family == "lightgbm" and param == "max_depth") else {}
        outs.append(
            call_tool(
                ctx,
                MODEL_SPEC,
                "validation_curve",
                family=family,
                param=param,
                values=GRIDS[param],
                **extra,
                **fixed,
            )
        )
    trials = 0
    if budget > 0:
        args = guard("optuna_search", {"family": family, "n_trials": budget})
        trials = args["n_trials"]
        outs.append(call_tool(ctx, MODEL_SPEC, "optuna_search", **args, **fixed))
    outs.append(call_tool(ctx, MODEL_SPEC, "leaderboard"))
    gap_args = guard("overfit_gap", {})
    outs.append(call_tool(ctx, MODEL_SPEC, "overfit_gap", **gap_args))
    outs += run_decision_checks(state, ctx, gap_args["cv_ref"])  # on the model carried forward
    resolver = RefResolver(ctx.paths, state)
    submission = Submission(
        name="submit_tuning",
        model=ModelingReport,
        description="Submit the tuning findings. Call once.",
        validate=tuning_validator(state, ctx, since, resolver),
    )
    task = (
        _task_header(state)
        + TUNING_TASK.format(family=family, curves=", ".join(params), trials=trials)
        + decision_task(state)
    )
    res = runtime.run_turn(
        MODEL_SPEC,
        step=step.id,
        task=task + "\nResults:\n" + _show(outs),
        ctx=ctx,
        submission=submission,
        tools=(),
    )
    if res.ok:
        add_findings(state, MODEL_BUILDER, res.submitted.findings, "tuning")
        finalize_models(state, ctx)
        optuna_ref = next((getattr(o, "ref", None) for o in outs if getattr(o, "trials", None) is not None), None)
        if optuna_ref is None:  # a retried step whose budget was spent by the first attempt: plot that search
            prev = [r for r in state.tool_calls[state.pass_start() :] if r.tool == "optuna_search" and r.ok]
            optuna_ref = load_tool_output(ctx, prev[-1].output_id).get("ref") if prev else None
        run_diagnostics(state, ctx, family=family, optuna_ref=optuna_ref)
    return res


def keep_untuned_model(state: RunState, ctx: ToolContext) -> TurnResult:
    """Fallback for the tuning step: rank only the models of the comparison, keep the selected one, run the
    same checks on it and record why. No Optuna and no LLM."""
    refs = [e.ref for e in state.experiments if e.ref]
    if not refs:
        raise ValueError("There is no compared model to keep; modeling must finish first.")
    lb = call_tool(ctx, MODEL_SPEC, "leaderboard", refs=refs)
    gap = call_tool(ctx, MODEL_SPEC, "overfit_gap", cv_ref=lb.selected_ref)
    run_decision_checks(state, ctx, lb.selected_ref)
    finding = FindingDraft(
        severity="medium",
        title="Tuning was not completed; the untuned model is kept",
        detail=f"No tuned model is used. {{{{ref:{lb.output_id}.selection_reason}}}} "
        f"{{{{ref:{gap.output_id}.explanation}}}}",
        evidence=[
            EvidenceRef(output_id=lb.output_id or "", field="selection_reason"),
            EvidenceRef(output_id=gap.output_id or "", field="severity"),
        ],
    )
    add_findings(state, MODEL_BUILDER, [finding], "tuning")
    finalize_models(state, ctx)
    run_diagnostics(state, ctx)
    return TurnResult(ok=True, stop_reason="submitted")


def run_diagnostics(
    state: RunState,
    ctx: ToolContext,
    *,
    family: str | None = None,
    optuna_ref: str | None = None,
) -> None:
    """Diagnostic charts for the UI and the report, run in code (no LLM): out-of-fold confusion matrix and ROC
    (classification) or residuals (regression) of the SELECTED model, and, after tuning, the Optuna history /
    importances and a learning curve. They need the in-memory CV results and Optuna study, so they must run
    inside the run. A failing diagnostic is logged and skipped; it never fails the step."""
    lb_id = next((r.output_id for r in reversed(state.tool_calls) if r.tool == "leaderboard" and r.ok), None)
    if lb_id is None:
        return
    ref = load_tool_output(ctx, lb_id)["selected_ref"]
    calls: list[tuple[str, dict[str, Any]]] = []
    if state.dataset.task_type == "regression":
        calls.append(("residuals_cv", {"cv_ref": ref}))
    else:
        calls.append(("confusion_matrix_cv", {"cv_ref": ref}))
        if state.dataset.task_type == "binary":
            calls.append(("roc_curve", {"cv_ref": ref}))
        # normally already run before the agent's turn (run_decision_checks); a safety net otherwise
        if not _ran_on(state, ctx, "calibration_check", ref):
            calls += _decision_calls(state, ref)
    if optuna_ref:
        calls.append(("optuna_plots", {"ref": optuna_ref}))
    if family:
        calls.append(("learning_curve", {"family": family, **_fixed(state)}))
    for tool, args in calls:
        try:
            call_tool(ctx, MODEL_SPEC, tool, **args)
        except Exception:  # noqa: BLE001 - diagnostics are extras
            logger.exception("diagnostic %s failed", tool)


def finalize_models(state: RunState, ctx: ToolContext) -> None:
    """Record every ranked CV result as an Experiment and mark the leaderboard's pick as the best one.

    Runs after a successful turn, from the LAST leaderboard (which ranks everything trained so far)."""
    lb_id = next((r.output_id for r in reversed(state.tool_calls) if r.tool == "leaderboard" and r.ok), None)
    if lb_id is None:
        return
    lb = load_tool_output(ctx, lb_id)
    exps: list[Experiment] = []
    best_id = None
    for row in lb["rows"]:
        res = get_cv(ctx, row["ref"])
        metrics = {k: float(v) for k, v in res.metrics_mean.items() if v == v and abs(v) != float("inf")}
        stds = {k: float(v) for k, v in res.metrics_std.items() if v == v and abs(v) != float("inf")}
        e = Experiment(
            id=f"E{len(exps) + 1}",
            model_family=res.family,  # type: ignore[arg-type]
            params={k: v for k, v in res.params.items()},
            feature_spec_id=res.spec.spec_id,
            cv={
                "scheme": res.plan.scheme,
                "folds": len(res.fold_scores),
                "seed": ctx.seed,
                "metric": res.metric,
                "higher_is_better": res.higher_is_better,
                "n_rows": int(len(res.y)),
                "fingerprint": res.plan.fingerprint,
            },
            metrics=metrics,
            metrics_std=stds,
            fit_seconds=round(res.fit_seconds, 3),
            output_id=res.ref.split(":")[0],
            ref=res.ref,
            selected=row["ref"] == lb["selected_ref"],
        )
        exps.append(e)
        if e.selected:
            best_id = e.id
    state.experiments, state.best_experiment_id = exps, best_id
    call_tool(ctx, MODEL_SPEC, "leaderboard_bar", refs=None)
