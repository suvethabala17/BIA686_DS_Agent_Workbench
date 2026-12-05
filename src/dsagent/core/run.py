"""Convenience: upload -> RunState -> held-out split (steps 1 and 3 of the run lifecycle).

``create_run`` does it in one call when the target is known. When the target is not known yet (the Principal
agent picks it), ``start_run`` loads the data and creates the RunState WITHOUT a split, and
``set_target_and_split``
finishes the job once the target is decided: the held-out split is still created exactly once, before any
modeling step.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from dsagent.core.config import RunLimits, load_limits
from dsagent.core.goals import wants_clustering, with_parsed_targets
from dsagent.core.loading import LoadResult, infer_task_type, load_dataset
from dsagent.core.paths import RunPaths
from dsagent.core.splitting import create_split
from dsagent.core.state import RunState, UserGoal, new_run_id, save_state, utcnow


def _make_state(
    loaded: LoadResult, goal: UserGoal, limits: RunLimits, run_id: str | None, auto_approve: bool = True
) -> RunState:
    return RunState(
        run_id=run_id or new_run_id(),
        created_at=utcnow(),
        dataset=loaded.dataset,
        goal=with_parsed_targets(goal),  # recall / precision / F1 targets in the goal text, parsed by code
        warnings=list(loaded.warnings),
        limits=limits,
        auto_approve=auto_approve,
    )


def create_run(
    path: str | Path,
    *,
    goal: str,
    target: str,
    time_column: str | None = None,
    metric: str | None = None,
    runs_root: str | Path | None = None,
    limits: RunLimits | None = None,
    run_id: str | None = None,
) -> RunState:
    """Load the file, enforce limits, create RunState, create the held-out split, persist ``state.json``."""
    limits = limits or load_limits()
    loaded = load_dataset(path, limits=limits, target=target, time_column=time_column)
    state = _make_state(loaded, UserGoal(text=goal, target=target, metric=metric), limits, run_id)
    RunPaths.for_run(state.run_id, runs_root).ensure()
    create_split(state, loaded.df, runs_root=runs_root, persist=False)
    save_state(state, runs_root)
    return state


def start_run(
    path: str | Path,
    *,
    goal: str,
    target: str | None = None,
    time_column: str | None = None,
    metric: str | None = None,
    runs_root: str | Path | None = None,
    limits: RunLimits | None = None,
    run_id: str | None = None,
    auto_approve: bool = True,
    task: str | None = None,
) -> tuple[RunState, pl.DataFrame]:
    """Load the file and create a RunState with NO split yet. Returns ``(state, loaded_frame)``.

    The frame is returned (not stored) so the caller can call ``set_target_and_split`` once the target is
    known. The loaded frame is never given to an agent.
    """
    limits = limits or load_limits()
    clustering = target is None and (task == "clustering" or (task is None and wants_clustering(goal)))
    if task == "clustering" and target is not None:
        raise ValueError("A clustering run has no target column; remove the target or pick prediction.")
    loaded = load_dataset(path, limits=limits, target=target, time_column=time_column)
    state = _make_state(
        loaded, UserGoal(text=goal, target=target, metric=None if clustering else metric), limits, run_id,
        auto_approve,
    )  # fmt: skip
    if clustering:
        state.dataset.task_type = "clustering"
        state.dataset.time_column = None
    RunPaths.for_run(state.run_id, runs_root).ensure()
    save_state(state, runs_root)
    return state, loaded.df


def set_target_and_split(
    state: RunState, df: pl.DataFrame, target: str, *, runs_root: str | Path | None = None
) -> None:
    """Record the target (and its inferred task type) and create the held-out split, once."""
    if target not in df.columns:
        raise ValueError(f"Target {target!r} is not a column of the dataset.")
    task, _, reasons = infer_task_type(df[target])
    if task is None:
        raise ValueError(f"Column {target!r} cannot be a target: {'; '.join(reasons)}.")
    state.dataset.target = target
    state.dataset.task_type = task
    state.goal.target = target
    create_split(state, df, runs_root=runs_root, persist=False)
    save_state(state, runs_root)
