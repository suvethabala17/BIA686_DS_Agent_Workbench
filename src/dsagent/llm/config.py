"""Typed loader for ``config/llm.yaml``.

Only this package reads LLM config. Agent code asks the adapter for a *role*
(e.g. ``"principal"``), never for a provider or model name.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_LLM_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "llm.yaml"


class ModelSpec(BaseModel):
    model: str
    temperature: float = 0.0
    max_tokens: int = 2048
    # Extra provider-neutral LiteLLM kwargs for this model, e.g. ``{reasoning_effort: minimal}`` to turn
    # "thinking" down. They are config, so agent code never hard-codes provider specifics.
    params: dict[str, Any] = Field(default_factory=dict)
    # Optional explicit prices (USD per million tokens). Used only when LiteLLM's own price table has no
    # entry for the model, so the run's cost estimate never silently reads zero.
    price_in_per_mtok: float | None = None
    price_out_per_mtok: float | None = None


class ProfileConfig(BaseModel):
    provider: str
    default: ModelSpec
    roles: dict[str, ModelSpec] = Field(default_factory=dict)
    requires_env: str | None = None

    def spec_for(self, role: str) -> ModelSpec:
        return self.roles.get(role, self.default)

    @property
    def is_offline_recipe(self) -> bool:
        """``provider: none``: the autopilot profile. There is no model; nothing is ever sent anywhere."""
        return self.provider == "none"


class ProviderConfig(BaseModel):
    api_key_env: str | None = None
    api_base: str | None = None
    rpm: int | None = None
    tpm: int | None = None


class CacheConfig(BaseModel):
    enabled: bool = True
    type: str = "disk"
    dir: str = ".cache/litellm"
    ttl_seconds: int = 604800


class RetryConfig(BaseModel):
    max_retries: int = 4
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0
    timeout_s: float = 60.0


class LLMConfig(BaseModel):
    active_profile: str = "claude_dev"
    fallback_order: list[str] = Field(default_factory=lambda: ["claude_dev", "dev", "backup"])
    agent_profiles: dict[str, str] = Field(default_factory=dict)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    profiles: dict[str, ProfileConfig]

    def profile_chain(self, role: str) -> list[str]:
        """Profiles to try for ``role``, in order: its assigned profile, then the fallback order."""
        active = self.profiles.get(self.active_profile)
        if active is not None and active.is_offline_recipe:
            return [self.active_profile]  # no model, so no fallback to one either
        first = self.agent_profiles.get(role, self.active_profile)
        chain = [first] + [p for p in self.fallback_order if p != first]
        return [p for p in chain if p in self.profiles]


def load_llm_config(path: str | Path | None = None) -> LLMConfig:
    """Load and validate the LLM config YAML."""
    p = Path(path or os.environ.get("DSAGENT_LLM_CONFIG") or DEFAULT_LLM_CONFIG_PATH)
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return LLMConfig.model_validate(raw)
