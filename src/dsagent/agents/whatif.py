"""Executing a what-if: a NEW child run that redoes the modeling (or clustering) steps with one change.

Deterministic: the same tools the Model Builder runs, no LLM. What the child may and may not see:

- it gets a COPY of the parent's training data and never a copy of the held-out test split (and its split is
  marked as used), so trying many changes can never turn into selecting on the test set. A child is judged on
  cross-validation only;
- the parent's exclusions are carried over; a column excluded by policy cannot be brought back here;
- the parent run folder is only read.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dsagent.agents.autopilot import _Run, write_clustering, write_segments
from dsagent.agents.clustering import apply_segments, run_cluster_battery
from dsagent.agents.common import add_findings
from dsagent.agents.model_builder import MODEL_SPEC, finalize_models
from dsagent.agents.runtime import call_tool
from dsagent.agents.tracing import Tracer
from dsagent.core.context import ToolContext
from dsagent.core.paths import RunPaths
from dsagent.core.plan import MODEL_BUILDER, STEP_OWNER
from dsagent.core.refs import RefError, RefResolver
from dsagent.core.state import (
    Decision,
    GoalTarget,
    Plan,
    PlanStep,
    RunState,
    StepKind,
    load_state,
    save_state,
    utcnow,
)
from dsagent.tools.chat import WhatIfChange, selected, what_if_problems
from dsagent.tools.features import DropOp, FeatureSpec, with_exclusions

logger = logging.getLogger("dsagent.agents.whatif")

FINISHED = (
    "what-if finished: judged on cross-validation of the training data; the held-out test split was not read"
)
CARRIED = "carried over from the run this what-if is based on"


def child_spec(parent: RunState, change: WhatIfChange, excluded: list[str]) -> FeatureSpec:
    """The parent's FeatureSpec without steps that read a dropped column, without drops of re-added columns."""
    spec = FeatureSpec.model_validate(parent.feature_spec or {})
    gone, back = set(change.drop_columns), set(change.add_columns)
    steps: list[Any] = []
    for step in spec.steps:
        if isinstance(step, DropOp):
            columns = [c for c in step.columns if c not in back]
            if columns:
                steps.append(DropOp(columns=columns))
            continue
        if step.op == "ratio":
            if not {step.numerator, step.denominator} & gone:
                steps.append(step)
        elif step.op == "interaction":
            if not set(step.columns) & gone:
                steps.append(step)
        else:
            columns = [c for c in step.columns if c not in gone]
            if columns:
                steps.append(step.model_copy(update={"columns": columns}))
    return with_exclusions(spec.model_copy(update={"steps": steps}), excluded)


def create_child(parent: RunState, change: WhatIfChange, run_id: str, runs_root: str | Path) -> RunState:
    """The child's RunState and data folder. Raises ``ValueError`` for a change that is not allowed."""
    problems = what_if_problems(parent, change)
    if problems:
        raise ValueError("; ".join(problems))
    dataset = parent.dataset.model_copy(deep=True)
    if dataset.split is not None:
        dataset.split.final_eval_done = True  # the child may never read it (and gets no copy of the file)
    goal = parent.goal.model_copy(deep=True)
    if change.metric:
        goal.metric = change.metric
    new_targets = [
        GoalTarget(metric=m, min_value=v, text=f"what-if {m} target")
        for m, v in (("recall", change.target_recall), ("precision", change.target_precision))
        if v is not None
    ]
    if new_targets:
        goal.constraints = [c for c in goal.constraints if not isinstance(c, GoalTarget)] + new_targets
    child = RunState(
        run_id=run_id,
        created_at=utcnow(),
        dataset=dataset,
        goal=goal,
        limits=parent.limits,
        mode=parent.mode,
        parent_run_id=parent.run_id,
        whatif=change.describe(),
    )
    resolver = RefResolver(RunPaths.for_run(parent.run_id, runs_root), parent)
    for d in parent.decisions:
        if d.column and d.status == "approved":
            try:  # the parent's reason as text: its references do not exist in the child
                why = f"{resolver.resolve(d.rationale)} ({CARRIED})"
            except RefError:
                why = CARRIED
            child.decisions.append(
                Decision(
                    id=f"D{len(child.decisions) + 1}",
                    agent=d.agent,
                    action=d.action,
                    column=d.column,
                    rationale=why,
                    status="approved",
                    auto_approved=True,
                )  # fmt: skip
            )
    for action, columns, why in (
        ("exclude_column", change.drop_columns, "What-if requested in chat: leave this column out."),
        ("keep_column", change.add_columns, "What-if requested in chat: use this column again."),
    ):
        for column in columns:
            child.decisions.append(
                Decision(
                    id=f"D{len(child.decisions) + 1}",
                    agent="user",
                    action=action,
                    column=column,  # type: ignore[arg-type]
                    rationale=why,
                    status="approved",
                )  # fmt: skip
            )
    kinds = (
        [(StepKind.cluster, "pending"), (StepKind.explain, "pending")]
        if parent.is_clustering
        else [(StepKind.features, "done"), (StepKind.modeling, "pending")]
    )
    child.plan = Plan(
        steps=[
            PlanStep(id=f"s{i + 1}", kind=k, agent=STEP_OWNER[k], status=s, depends_on=[f"s{i}"] if i else [])
            for i, (k, s) in enumerate(kinds)
        ],
        notes=[f"What-if on run {parent.run_id}: {change.describe()}."],
    )
    if not parent.is_clustering:
        child.feature_spec = child_spec(parent, change, child.excluded_columns()).model_dump(mode="json")
    source = RunPaths.for_run(parent.run_id, runs_root)
    paths = RunPaths.for_run(run_id, runs_root).ensure()
    shutil.copyfile(source.train_parquet, paths.train_parquet)  # the training data only
    save_state(child, runs_root)
    return child


def _modeling(ctx: ToolContext, child: RunState, parent: RunState, change: WhatIfChange) -> None:
    base = selected(parent)
    fixed: dict[str, Any] = {"spec": child.feature_spec or {}}
    if child.goal.metric:
        fixed["metric"] = child.goal.metric
    call_tool(ctx, MODEL_SPEC, "baseline", **fixed)
    families = [] if change.only_threshold else ["random_forest", "lightgbm", "xgboost"]
    for family in families:
        call_tool(ctx, MODEL_SPEC, "train_cv", family=family, **fixed)
    # the parent's chosen model, unchanged, on the same folds: the effect of the change alone
    if (
        base is not None
        and base.model_family != "dummy"
        and (base.params or base.model_family not in ["linear", *families])
    ):
        call_tool(ctx, MODEL_SPEC, "train_cv", family=base.model_family, params=base.params, **fixed)
    lb = call_tool(ctx, MODEL_SPEC, "leaderboard")
    call_tool(ctx, MODEL_SPEC, "overfit_gap", cv_ref=lb.selected_ref)
    if child.dataset.task_type == "binary":
        # a threshold-only question is about the parent's model, not about whichever ranks first now
        ref = lb.selected_ref
        if change.only_threshold and base is not None:
            ref = next(
                (r.ref for r in lb.rows if r.family == base.model_family and dict(r.params) == base.params),
                ref,
            )
        args: dict[str, Any] = {"cv_ref": ref}
        targets = child.goal.targets()
        if targets:
            args[f"target_{targets[0].metric}"] = targets[0].min_value
        if change.threshold is not None:
            args["at_threshold"] = change.threshold
        call_tool(ctx, MODEL_SPEC, "threshold_analysis", **args)
        finalize_models(child, ctx)
        if ref != lb.selected_ref:
            for e in child.experiments:
                e.selected = e.ref == ref
            child.best_experiment_id = next((e.id for e in child.experiments if e.selected), None)
    else:
        finalize_models(child, ctx)


def run_what_if(parent_run_id: str, change: WhatIfChange, *, runs_root: str | Path, run_id: str) -> RunState:
    """Create the child run and execute it. Returns the finished child state."""
    parent = load_state(parent_run_id, runs_root)
    child = create_child(parent, change, run_id, runs_root)
    tracer = Tracer(RunPaths.for_run(run_id, runs_root).trace_jsonl)
    ctx = ToolContext.from_run(child, runs_root, agent=MODEL_BUILDER)
    step = next(s for s in child.plan.steps if s.status == "pending")  # type: ignore[union-attr]
    node = "model_builder"
    tracer.event("node_start", node=node)
    step.status, step.attempts = "running", 1
    try:
        if child.is_clustering:
            run_cluster_battery(ctx, child)
            view = _Run(SimpleNamespace(state=child), ctx)  # type: ignore[arg-type]
            add_findings(child, MODEL_BUILDER, write_clustering(view).findings, "model")
            step.status = "done"
            tracer.event("node", node="model_builder")
            node = "explainer"
            tracer.event("node_start", node=node)
            apply_segments(ctx, child, write_segments(view))
        else:
            _modeling(ctx, child, parent, change)
        for s in child.plan.steps:  # type: ignore[union-attr]
            s.status = "done"
        child.stop_reason = FINISHED
    except Exception:
        step.status = "failed"
        child.stop_reason = "the what-if run failed"
        raise
    finally:
        tracer.event("node", node=node)
        save_state(child, runs_root)
    return child
