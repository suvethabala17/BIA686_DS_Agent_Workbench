"""Response cache for the LLM adapter (development: repeated identical requests cost nothing).

Why not LiteLLM's own cache: the installed LiteLLM dropped its ``disk`` backend, and on every cache HIT it
imports a
proxy module that needs the optional ``soundfile`` package, so a hit raises ``ModuleNotFoundError``. This
cache
sits in the adapter instead, keyed on the whole request (model, messages, tools, sampling params), and stores
only the normalized reply (text, tool calls, token usage). It never stores request headers or API keys.

``type: disk`` (``config/llm.yaml``) persists to a ``diskcache`` directory; ``type: local`` is in-memory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_KEY_FIELDS = ("model", "messages", "tools", "temperature", "max_tokens", "response_format")


class ResponseCache:
    def __init__(self, kind: str = "disk", directory: str | Path = ".cache/llm", ttl_seconds: int = 604800):
        self.ttl = ttl_seconds
        self._mem: dict[str, dict[str, Any]] = {}
        self._disk = None
        if kind == "disk":
            import diskcache

            Path(directory).mkdir(parents=True, exist_ok=True)
            self._disk = diskcache.Cache(str(directory))

    @staticmethod
    def key(request: dict[str, Any]) -> str:
        """Stable hash of everything that determines the reply (provider extras like reasoning effort too)."""
        extras = {
            k: v
            for k, v in request.items()
            if k not in _KEY_FIELDS and k not in ("timeout", "drop_params", "api_base", "api_key")
        }
        doc = {k: request.get(k) for k in _KEY_FIELDS} | {"extras": extras}
        return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        return self._disk.get(key, default=None) if self._disk is not None else self._mem.get(key)

    def set(self, key: str, reply: dict[str, Any]) -> None:
        if self._disk is not None:
            self._disk.set(key, reply, expire=self.ttl)
        else:
            self._mem[key] = reply
