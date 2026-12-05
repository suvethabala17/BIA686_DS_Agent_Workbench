"""Typed loader for ``config/limits.yaml`` (resource limits, seeds, split settings).

The loaded object is also snapshotted into ``RunState.limits`` so every run is reproducible.
Nothing here depends on the UI or on any LLM provider.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


# ======================================================================================================
# orchestrator policies (config/orchestrator.yaml)
# ======================================================================================================
DEFAULT_ORCHESTRATOR_PATH = DEFAULT_LIMITS_PATH.parent / "orchestrator.yaml"

# "plan" and "review" are the Principal's turns; the others are the plan step kinds
STEP_KEYS: tuple[str, ...] = (
    "plan", "profile", "quality", "review", "features", "cluster", "modeling", "tuning", "explain",
    "critique", "final_evaluation", "report",
)  # fmt: skip
# which fallbacks exist for which step ("autopilot": the fixed no-LLM recipe for that step)
STEP_FALLBACKS: dict[str, tuple[str, ...]] = {
    **{k: ("autopilot",) for k in STEP_KEYS},
    "features": ("autopilot", "baseline_features"),
    "tuning": ("autopilot", "untuned_model"),
    "explain": ("autopilot", "permutation_importance"),
    "report": ("autopilot", "template_report"),
    "final_evaluation": (),
}
SKIPPABLE_STEPS: tuple[str, ...] = ("review", "tuning", "explain")  # the run is still sound without them
Precondition = Literal[
    "data_loaded", "target_set", "data_split", "features_chosen", "models_compared", "model_selected",
    "clusters_chosen", "critic_signoff",
]  # fmt: skip
Fallback = Literal[
    "autopilot", "baseline_features", "untuned_model", "permutation_importance", "template_report"
]


class StepPolicy(_Cfg):
    """What the orchestrator does around one step: check, try (and retry), time out, then recover."""

    preconditions: list[Precondition] = Field(default_factory=list)
    max_attempts: int | None = Field(None, ge=1)  # None: limits.agents.max_attempts_per_step
    backoff_s: float = Field(2.0, ge=0, description="Wait before the first retry.")
    backoff_factor: float = Field(2.0, ge=1)
    timeout_s: float | None = Field(
        None, gt=0, description="Per attempt; checked between LLM requests and tool calls (cooperative)."
    )
    fallbacks: list[Fallback] = Field(default_factory=list)  # tried in order once attempts are used up
    on_exhausted: Literal["skip", "stop"] = "stop"


def _default_steps() -> dict[str, StepPolicy]:
    def p(pre: tuple[str, ...], timeout: float | None, *fallbacks: str, **kw) -> StepPolicy:
        return StepPolicy(preconditions=list(pre), timeout_s=timeout, fallbacks=list(fallbacks), **kw)

    return {
        "plan": p(("data_loaded",), 300, "autopilot"),
        "profile": p(("data_loaded",), 600, "autopilot"),
        "quality": p(("data_loaded",), 600, "autopilot"),
        "review": p(("data_loaded",), 300, "autopilot", on_exhausted="skip"),
        "features": p(("target_set", "data_split"), 900, "autopilot", "baseline_features"),
        "cluster": p(("data_loaded",), 1200, "autopilot"),
        "modeling": p(("data_split", "features_chosen"), 1200, "autopilot"),
        "tuning": p(("models_compared",), 1500, "autopilot", "untuned_model", on_exhausted="skip"),
        "explain": p(("data_loaded",), 900, "autopilot", "permutation_importance", on_exhausted="skip"),
        "critique": p(("data_loaded",), 600, "autopilot"),
        "final_evaluation": p(("model_selected", "critic_signoff"), None, max_attempts=1),
        "report": p(("data_loaded",), 600, "template_report", max_attempts=1),
    }


class LLMFailurePolicy(_Cfg):
    # switch_profile: dsagent.llm moves to the next profile of llm.yaml's fallback_order (and says so)
    # stop: no profile switch, no retry; the run stops with the provider's error
    on_provider_failure: Literal["switch_profile", "stop"] = "switch_profile"


class PlaybookPolicy(_Cfg):
    max_tokens_per_agent: int = Field(600, ge=0)  # situational playbook text per agent turn (~4 chars/token)


class OrchestratorConfig(_Cfg):
    """Snapshot of ``config/orchestrator.yaml``. A step the file does not mention keeps its default."""

    llm: LLMFailurePolicy = Field(default_factory=LLMFailurePolicy)
    playbooks: PlaybookPolicy = Field(default_factory=PlaybookPolicy)
    steps: dict[str, StepPolicy] = Field(default_factory=_default_steps)

    @model_validator(mode="before")
    @classmethod
    def _merge(cls, data):
        if isinstance(data, dict) and isinstance(data.get("steps"), dict):
            unknown = sorted(set(data["steps"]) - set(STEP_KEYS))
            if unknown:
                raise ValueError(f"unknown step(s) {unknown}; known: {', '.join(STEP_KEYS)}")
            base = {k: v.model_dump() for k, v in _default_steps().items()}
            for key, given in data["steps"].items():
                given = given.model_dump() if isinstance(given, StepPolicy) else (given or {})
                base[key] = {**base[key], **given}
            data = {**data, "steps": base}
        return data

    @model_validator(mode="after")
    def _check(self):
        for key, pol in self.steps.items():
            bad = [f for f in pol.fallbacks if f not in STEP_FALLBACKS[key]]
            if bad:
                raise ValueError(
                    f"step {key!r} has no fallback {bad}; available: {list(STEP_FALLBACKS[key]) or 'none'}"
                )
            if pol.on_exhausted == "skip" and key not in SKIPPABLE_STEPS:
                raise ValueError(f"step {key!r} cannot be skipped; only {', '.join(SKIPPABLE_STEPS)} can")
        if self.steps["final_evaluation"].max_attempts not in (None, 1):
            raise ValueError("final_evaluation is never retried: the held-out test split is read only once")
        return self

    def policy(self, step: str) -> StepPolicy:
        return self.steps[step]

    def max_attempts(self, step: str, limits: RunLimits) -> int:
        if step == "final_evaluation":
            return 1
        return self.steps[step].max_attempts or limits.agents.max_attempts_per_step


def load_orchestrator(path: str | Path | None = None) -> OrchestratorConfig:
    """Load and validate ``config/orchestrator.yaml`` (``DSAGENT_ORCHESTRATOR_CONFIG`` overrides the path)."""
    p = Path(path or os.environ.get("DSAGENT_ORCHESTRATOR_CONFIG") or DEFAULT_ORCHESTRATOR_PATH)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return OrchestratorConfig.model_validate(raw)


def load_limits(path: str | Path | None = None) -> RunLimits:
    """Load and validate the limits YAML (``DSAGENT_LIMITS_CONFIG`` overrides the default path)."""
    p = Path(path or os.environ.get("DSAGENT_LIMITS_CONFIG") or DEFAULT_LIMITS_PATH)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return RunLimits.model_validate(raw)


def default_runs_root() -> Path:
    """Where runs live: ``$DSAGENT_RUNS_DIR`` or ``./runs`` (relative to the working directory)."""
    return Path(os.environ.get("DSAGENT_RUNS_DIR") or "runs")
