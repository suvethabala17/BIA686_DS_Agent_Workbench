"""ToolContext: what every tool receives. It carries the data a tool may see, and nothing else.

- ``scope="train"``: the frame is the *train* split (or a frame the caller declares to be training data).
  Tools that look at the target (association, leakage screens) require this scope.
- ``scope="pre_split"``: the loaded frame before the split exists. Only schema-level tools (profiling,
  target suggestion) should run here.

A context never contains the held-out test split; ``from_run`` only loads ``train.parquet``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl

from dsagent.core.config import RunLimits, load_limits
from dsagent.core.loading import infer_column_meta, infer_task_type
from dsagent.core.paths import RunPaths
from dsagent.core.splitting import load_train
from dsagent.core.state import ColumnMeta, RunState, SemanticType, TaskType


class ScopeError(RuntimeError):
    """A tool that needs training data was given a pre-split frame."""


@dataclass
class ToolContext:
    df: pl.DataFrame
    scope: Literal["pre_split", "train"] = "train"
    target: str | None = None
    task_type: TaskType | None = None
    time_column: str | None = None
    seed: int = 42
    limits: RunLimits = field(default_factory=load_limits)
    agent: str | None = None
    state: RunState | None = None
    paths: RunPaths | None = None
    columns: list[ColumnMeta] = field(default_factory=list)
    # In-memory results that later tools refer to by ``output_id`` (e.g. out-of-fold predictions for charts).
    # Never persisted and never shown to an agent; a resumed run simply re-runs the producing tool.
    cache: dict[str, Any] = field(default_factory=dict)
    current_output_id: str | None = None  # set by @tool while a tool body runs
    _counter: int = 0

    def __post_init__(self) -> None:
        if not self.columns:
            self.columns = infer_column_meta(self.df)
        if self.target is not None and self.task_type is None:
            self.task_type = infer_task_type(self.df[self.target])[0]
        if self.state is not None:
            self._counter = len(self.state.tool_calls)

    # ---- constructors ----
    @classmethod
    def from_run(
        cls, state: RunState, runs_root: str | Path | None = None, agent: str | None = None
    ) -> ToolContext:
        """Context over the TRAIN split of a run (a clustering run has no split: all rows). Tool outputs are
        persisted under the run directory."""
        ds = state.dataset
        return cls(
            df=load_train(state, runs_root),
            scope="train",
            target=ds.target,
            task_type=ds.task_type,
            time_column=ds.time_column,
            seed=state.limits.seed,
            limits=state.limits,
            agent=agent,
            state=state,
            paths=RunPaths.for_run(state.run_id, runs_root).ensure(),
            columns=list(ds.columns),
        )

    @classmethod
    def from_frame(
        cls,
        df: pl.DataFrame,
        *,
        target: str | None = None,
        task_type: TaskType | None = None,
        time_column: str | None = None,
        scope: Literal["pre_split", "train"] = "train",
        seed: int | None = None,
        limits: RunLimits | None = None,
        agent: str | None = None,
    ) -> ToolContext:
        """Ad-hoc context (tests, notebooks). Nothing is persisted.

        The caller vouches that ``df`` is train data.
        """
        limits = limits or load_limits()
        return cls(
            df=df,
            scope=scope,
            target=target,
            task_type=task_type,
            time_column=time_column,
            seed=limits.seed if seed is None else seed,
            limits=limits,
            agent=agent,
        )

    # ---- helpers ----
    @property
    def n_jobs(self) -> int:
        return self.limits.compute.n_jobs

    def require_train(self, tool: str) -> None:
        if self.scope != "train":
            raise ScopeError(
                f"{tool} looks at the target and must run on the train split, not a pre-split frame."
            )

    def resolve_target(self, override: str | None = None) -> str:
        t = override or self.target
        if not t:
            raise ValueError("This tool needs a target column; none was given and the context has none.")
        if t not in self.df.columns:
            raise ValueError(f"Target {t!r} is not a column of the data.")
        return t

    def semantic(self, name: str) -> SemanticType:
        for c in self.columns:
            if c.name == name:
                return c.semantic_type
        return "unknown"

    def columns_of(self, *types: SemanticType, exclude_target: bool = True) -> list[str]:
        return [
            c.name
            for c in self.columns
            if c.semantic_type in types and not (exclude_target and c.name == self.target)
        ]

    def feature_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.name != self.target]

    def next_output_id(self, tool: str) -> str:
        if self.state is not None:  # several contexts may share one run (pre-split, train): never reuse an id
            self._counter = max(self._counter, len(self.state.tool_calls))
        self._counter += 1
        return f"{tool}-{self._counter:03d}"
