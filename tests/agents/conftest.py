"""Shared helpers for agent tests: a scripted fake LLM (no network, no real provider) around the real
adapter."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from dsagent.agents.runtime import AgentRuntime
from dsagent.agents.tracing import Tracer
from dsagent.core.context import ToolContext
from dsagent.core.paths import RunPaths
from dsagent.llm import LLMAdapter, load_llm_config


def reply(
    *calls: tuple[str, dict[str, Any]], content: str | None = None, pt: int = 120, ct: int = 30
) -> dict:
    """A fake provider response: zero or more tool calls and/or text."""
    return {
        "choices": [
            {
                "message": {
                    "content": content,
                    "tool_calls": [
                        {"id": f"c{i}", "function": {"name": n, "arguments": json.dumps(a)}}
                        for i, (n, a) in enumerate(calls)
                    ]
                    or None,
                }
            }
        ],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct},
        "_hidden_params": {"cache_hit": False},
    }


def last_tool_json(kw: dict[str, Any]) -> dict[str, Any]:
    """Parsed JSON of the most recent tool message in a request (to read the real output_id)."""
    for m in reversed(kw["messages"]):
        if m["role"] == "tool":
            return json.loads(m["content"])
    raise AssertionError("no tool message yet")


def tool_messages(kw: dict[str, Any]) -> list[str]:
    return [m["content"] for m in kw["messages"] if m["role"] == "tool"]


class Script:
    """Stand-in for ``litellm.completion``: replays a queue of replies (dicts, exceptions or callables that
    receive the request kwargs) and records every request."""

    def __init__(self, *replies: Any) -> None:
        self.queue: list[Any] = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, **kw: Any) -> Any:
        self.requests.append(kw)
        if not self.queue:
            raise AssertionError("scripted LLM ran out of replies")
        r = self.queue.pop(0)
        if callable(r):
            r = r(kw)
        if isinstance(r, Exception):
            raise r
        return r

    @property
    def exhausted(self) -> bool:
        return not self.queue


def offered_tools(kw: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in kw.get("tools", [])]


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def make_llm(script: Callable[..., Any], run_id: str = "t", profile: str = "dev") -> LLMAdapter:
    cfg = load_llm_config()
    cfg.active_profile, cfg.fallback_order = profile, [profile, "backup"]  # pinned: tests need no real key
    return LLMAdapter(cfg, completion_fn=script, enable_cache=False, run_id=run_id, sleep=lambda s: None)


@pytest.fixture
def make_runtime(keys, small_run, runs_root):
    """``make_runtime(script) -> (runtime, ctx, state, llm)`` over the real ``small_run`` (train split)."""

    def build(script: Callable[..., Any]):
        llm = make_llm(script, small_run.run_id)
        tracer = Tracer(RunPaths.for_run(small_run.run_id, runs_root).trace_jsonl)
        runtime = AgentRuntime(llm, small_run, tracer)
        ctx = ToolContext.from_run(small_run, runs_root)
        return runtime, ctx, small_run, llm

    return build
