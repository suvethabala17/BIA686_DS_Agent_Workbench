"""Held-out test split: created once, readable once, only by the final-evaluation step.

- ``create_split`` writes ``train.parquet`` / ``test.parquet`` and records ``SplitInfo`` (with sha256 of both
  files). It refuses to run twice for the same run.
- ``load_train`` is unrestricted. ``load_test_for_final_eval`` raises ``HeldOutAccessError``
  unless it is called
  inside ``step_scope(StepKind.final_evaluation)``, the file hash still matches, and it has not been called
  before (the flag is persisted to ``state.json``).

This is a guard against *accidental* use by tools and agents, not a security boundary: any in-process code can
enter ``step_scope``. The critic's methodology checklist verifies from ``tool_calls``
that nothing else touched it.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from dsagent.core.paths import RunPaths
from dsagent.core.state import RunState, RunWarning, SplitInfo, StepKind, save_state, utcnow

logger = logging.getLogger("dsagent.core.splitting")

_current_step: ContextVar[StepKind | None] = ContextVar("dsagent_current_step", default=None)


class SplitError(RuntimeError):
    """The split could not be created (or already exists)."""


class HeldOutAccessError(PermissionError):
    """The held-out test split was requested outside the final-evaluation step, or a second time."""


@contextmanager
def step_scope(kind: StepKind) -> Iterator[None]:
    """Declare which plan step is currently executing (used to guard the test split)."""
    token = _current_step.set(kind)
    try:
        yield
    finally:
        _current_step.reset(token)


def current_step() -> StepKind | None:
    return _current_step.get()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def create_split(
    state: RunState,
    df: pl.DataFrame,
    *,
    runs_root: str | Path | None = None,
    test_size: float | None = None,
    seed: int | None = None,
    persist: bool = True,
) -> SplitInfo:
    """Create the held-out test split ONCE and record it in ``state.dataset.split``.

    Strategy: ``time`` if ``state.dataset.time_column`` is set (the last ``test_size`` share by time becomes
    test); else ``stratified`` for classification (falling back to ``random`` with a warning when a
    class is too
    small); else ``random``. Rows with a missing target are dropped (with a warning).
    """
    ds = state.dataset
    if ds.split is not None:
        raise SplitError("A held-out split already exists for this run; it is created exactly once.")
    if ds.target is None or ds.target not in df.columns:
        raise SplitError("Cannot split without a target column.")
    limits = state.limits
    test_size = limits.split.test_size if test_size is None else test_size
    seed = limits.seed if seed is None else seed

    n_null = int(df[ds.target].null_count())
    if n_null:
        df = df.filter(pl.col(ds.target).is_not_null())
        state.warnings.append(
            RunWarning(
                code="NULL_TARGET_ROWS_DROPPED",
                message=f"Dropped {n_null} rows with a missing target before splitting.",
                source="core.splitting",
            )
        )
    n = df.height
    if n < 10:
        raise SplitError(f"Only {n} usable rows; need at least 10 to split.")
    classification = ds.task_type in ("binary", "multiclass")
    idx = np.arange(n)

    if ds.time_column:
        if ds.time_column not in df.columns:
            raise SplitError(f"Time column {ds.time_column!r} not in data.")
        strategy = "time"
        order = (
            df.with_row_index("__i")
            .sort(ds.time_column, nulls_last=False, maintain_order=True)["__i"]
            .to_numpy()
        )
        n_test = max(1, int(round(n * test_size)))
        train_idx, test_idx = order[: n - n_test], order[n - n_test :]
    else:
        strategy = "stratified" if (classification and limits.split.stratify) else "random"
        if strategy == "stratified":
            y = df[ds.target].cast(pl.String).to_numpy()
            try:
                train_idx, test_idx = train_test_split(
                    idx, test_size=test_size, random_state=seed, stratify=y
                )
            except ValueError as exc:
                strategy = "random"
                state.warnings.append(
                    RunWarning(
                        code="STRATIFY_FALLBACK",
                        message=f"Stratified split impossible ({exc}); used a random split.",
                        source="core.splitting",
                    )
                )
        if strategy == "random":
            train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed)
        train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)

    paths = RunPaths.for_run(state.run_id, runs_root).ensure()
    df[train_idx.tolist()].write_parquet(paths.train_parquet)
    df[test_idx.tolist()].write_parquet(paths.test_parquet)
    info = SplitInfo(
        strategy=strategy,  # type: ignore[arg-type]
        test_size=test_size,
        seed=seed,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        train_sha256=_sha256(paths.train_parquet),
        test_sha256=_sha256(paths.test_parquet),
        created_at=utcnow(),
    )
    ds.split = info
    ds.n_rows_used = n
    if persist:
        save_state(state, runs_root)
    logger.info("split created: %s train=%d test=%d", strategy, info.n_train, info.n_test)
    return info


def load_train(state: RunState, runs_root: str | Path | None = None) -> pl.DataFrame:
    """Read the train split (verifying its hash). Unrestricted: all development happens on train."""
    split = state.dataset.split
    expected = split.train_sha256 if split is not None else state.dataset.unsplit_sha256
    if expected is None:
        raise SplitError("No split has been created for this run.")
    path = RunPaths.for_run(state.run_id, runs_root).train_parquet
    if _sha256(path) != expected:
        raise SplitError("train.parquet does not match the recorded hash; refusing to use it.")
    return pl.read_parquet(path)


def save_unsplit(state: RunState, df: pl.DataFrame, *, runs_root: str | Path | None = None) -> str:
    """Clustering only: save the whole loaded frame as the run's development data (there is no
    target, so there
    is no held-out split) and record its hash."""
    ds = state.dataset
    if ds.split is not None or ds.target is not None:
        raise SplitError("A run with a target uses a held-out split, not the whole frame.")
    if df.height < 20:
        raise SplitError(f"Only {df.height} rows; clustering needs at least 20.")
    paths = RunPaths.for_run(state.run_id, runs_root).ensure()
    df.write_parquet(paths.train_parquet)
    ds.unsplit_sha256 = _sha256(paths.train_parquet)
    ds.n_rows_used = df.height
    save_state(state, runs_root)
    return ds.unsplit_sha256


def load_test_for_final_eval(
    state: RunState, runs_root: str | Path | None = None, *, persist: bool = True
) -> pl.DataFrame:
    """Read the held-out test split. Allowed once, and only inside the ``final_evaluation`` step.

    Raises ``HeldOutAccessError`` when called outside ``step_scope(StepKind.final_evaluation)`` or when the
    final evaluation has already happened. On success it flips ``final_eval_done`` and persists the state, so
    a second call (even from a new process) raises.
    """
    split = state.dataset.split
    if split is None:
        raise SplitError("No split has been created for this run.")
    step = current_step()
    if step is not StepKind.final_evaluation:
        raise HeldOutAccessError(
            f"The held-out test split may only be read in the final_evaluation step (current step: {step})."
        )
    if split.final_eval_done:
        raise HeldOutAccessError("The held-out test split was already used; final evaluation runs once.")
    path = RunPaths.for_run(state.run_id, runs_root).test_parquet
    if _sha256(path) != split.test_sha256:
        raise HeldOutAccessError("test.parquet does not match the recorded hash; it was modified.")
    df = pl.read_parquet(path)
    split.final_eval_done = True
    if persist:
        save_state(state, runs_root)
    logger.warning("held-out test split read for final evaluation (run %s)", state.run_id)
    return df
