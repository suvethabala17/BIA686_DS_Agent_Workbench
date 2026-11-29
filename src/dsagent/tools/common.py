"""Shared building blocks for tools: strict row models, the ``Issue`` model, feature encoding.

Tools never import an LLM or UI module. Everything here is deterministic.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolOutput
from dsagent.core.state import SEVERITY_ORDER, Severity


class Row(BaseModel):
    """Strict nested model used inside tool outputs."""

    model_config = ConfigDict(extra="forbid")


class Issue(Row):
    """One finding of a quality/leakage/profiling tool.

    ``kind`` is a stable machine code (e.g. ``duplicate_rows``). ``columns`` is empty for dataset-level
    issues. ``severity`` never says "critical" for heuristics labeled ``possible``.
    """

    kind: str
    columns: list[str] = Field(default_factory=list)
    severity: Severity
    message: str
    confidence: str = "measured"  # "measured" (computed) or "possible" (name heuristic)
    metrics: dict[str, float | int | str | None] = Field(default_factory=dict)


class IssueOutput(ToolOutput):
    """Base for tools that report issues."""

    issues: list[Issue] = Field(default_factory=list)

    @property
    def max_severity(self) -> Severity | None:
        if not self.issues:
            return None
        return max((i.severity for i in self.issues), key=lambda s: SEVERITY_ORDER[s])


def severity_at_least(sev: str, minimum: str) -> bool:
    return SEVERITY_ORDER[sev] >= SEVERITY_ORDER[minimum]


def top_columns(issues: list[Issue], n: int = 5) -> str:
    """Compact ``a, b, c (+2)`` list of the columns named in ``issues``."""
    cols: list[str] = []
    for i in issues:
        cols.extend(c for c in i.columns if c not in cols)
    shown = ", ".join(cols[:n])
    return shown + (f" (+{len(cols) - n})" if len(cols) > n else "")


# ---- numeric encoding for model-based screens ------------------------------------------------------
def encode_column(s: pl.Series, semantic: str) -> np.ndarray:
    """One column -> float64 array (NaN for missing). Categories become ordinal codes (dense rank)."""
    if semantic == "datetime" or s.dtype in (pl.Date, pl.Datetime):
        return (
            s.cast(pl.Datetime("us"))
            .dt.epoch("s")
            .cast(pl.Float64)
            .fill_null(np.nan)
            .to_numpy()
            .astype(float)
        )
    if s.dtype == pl.Boolean:
        return s.cast(pl.Float64).fill_null(np.nan).to_numpy().astype(float)
    if s.dtype.is_numeric():
        return s.cast(pl.Float64).fill_null(np.nan).to_numpy().astype(float)
    codes = s.cast(pl.String).rank("dense").cast(pl.Float64)
    return codes.fill_null(np.nan).to_numpy().astype(float)


def encode_target(ctx: ToolContext, target: str) -> tuple[np.ndarray, list[str] | None]:
    """Target -> array. Classification: integer codes (+ class labels). Regression: float values."""
    s = ctx.df[target]
    if ctx.task_type in ("binary", "multiclass"):
        labels = s.cast(pl.String).fill_null("__missing__").to_numpy()
        classes, codes = np.unique(labels, return_inverse=True)
        return codes.astype(int), [str(c) for c in classes]
    return s.cast(pl.Float64).to_numpy().astype(float), None


def sample_rows(n: int, max_rows: int, seed: int) -> np.ndarray:
    """Seeded row subset (sorted) of at most ``max_rows`` rows."""
    if n <= max_rows:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=max_rows, replace=False))
