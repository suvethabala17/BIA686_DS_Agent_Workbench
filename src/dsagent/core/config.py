"""Typed loader for ``config/limits.yaml`` (resource limits, seeds, split settings).

The loaded object is also snapshotted into ``RunState.limits`` so every run is reproducible.
Nothing here depends on the UI or on any LLM provider.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_LIMITS_PATH = Path(__file__).resolve().parents[3] / "config" / "limits.yaml"


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataLimits(_Cfg):
    max_rows: int = 100_000
    sample_strategy: Literal["stratified", "random"] = "stratified"
    max_columns: int = 500
    max_upload_mb: int = 200


class SplitLimits(_Cfg):
    test_size: float = Field(0.2, gt=0.0, lt=1.0)
    stratify: bool = True
    cv_folds: int = Field(5, ge=2)


class ComputeLimits(_Cfg):
    n_jobs: int = 2
    device: Literal["cpu"] = "cpu"


class TuningLimits(_Cfg):
    optuna_max_trials: int = 50
    optuna_timeout_s: int = 900
    early_stopping_rounds: int = 50
    agent_max_trials: int = Field(15, ge=1)  # trials an agent run may spend in total (tool cap is 30)


class ExplainLimits(_Cfg):
    shap_max_rows: int = 2000


class SandboxLimits(_Cfg):
    timeout_s: int = 30
    memory_limit_mb: int = 1024


class AgentLimits(_Cfg):
    """Guards for the agent runtime and graph (``agents:`` in limits.yaml)."""

    max_tool_calls_per_turn: int = Field(16, ge=1)  # successful + failed tool calls in one agent turn
    max_errors_per_turn: int = Field(5, ge=1)  # rejected/invalid calls and bad replies before the turn fails
    max_attempts_per_step: int = Field(2, ge=1)  # whole-turn retries of one plan step
    max_llm_requests_per_run: int = Field(80, ge=1)  # LLM request budget for the whole run
    max_graph_steps: int = Field(24, ge=1)  # graph node executions per run
    max_reopens: int = Field(1, ge=0)  # steps the Critic may reopen in one run
    history_keep_exchanges: int = Field(2, ge=1)  # tool exchanges kept in full in the LLM history
    max_tool_result_tokens: int = Field(600, ge=100)  # cap on one tool-result message (~4 chars/token)


class RunLimits(_Cfg):
    """Snapshot of ``config/limits.yaml``."""

    seed: int = 42
    agents: AgentLimits = Field(default_factory=AgentLimits)
    data: DataLimits = Field(default_factory=DataLimits)
    split: SplitLimits = Field(default_factory=SplitLimits)
    compute: ComputeLimits = Field(default_factory=ComputeLimits)
    tuning: TuningLimits = Field(default_factory=TuningLimits)
    explain: ExplainLimits = Field(default_factory=ExplainLimits)
    sandbox: SandboxLimits = Field(default_factory=SandboxLimits)


def load_limits(path: str | Path | None = None) -> RunLimits:
    """Load and validate the limits YAML (``DSAGENT_LIMITS_CONFIG`` overrides the default path)."""
    p = Path(path or os.environ.get("DSAGENT_LIMITS_CONFIG") or DEFAULT_LIMITS_PATH)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return RunLimits.model_validate(raw)


def default_runs_root() -> Path:
    """Where runs live: ``$DSAGENT_RUNS_DIR`` or ``./runs`` (relative to the working directory)."""
    return Path(os.environ.get("DSAGENT_RUNS_DIR") or "runs")
