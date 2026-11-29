"""Run trace: ``runs/<run_id>/trace.jsonl``, one JSON object per line.

Event types (every event has ``seq``, ``ts``, ``type``):

- ``llm``   one per LLM request: agent, step, role, profile, model, latency_s, prompt_tokens,
            completion_tokens, cache_hit, fell_back, n_tool_calls (requested), error
- ``tool``  one per tool call an agent made: agent, step, tool, ok, error, rejected (``not_allowed`` |
            ``invalid_arguments`` | ``call_limit`` | ``bad_json``), output_id, seconds
- ``submit`` the agent's final structured answer: agent, step, name, ok, error
- ``llm_event`` adapter events; ``event`` is one of retry | fallback | profile_skipped | rate_limit_wait, plus
            its details (error, attempt, delay_s, from, to, seconds)
- ``node``  graph node boundaries: node, step, seconds
- ``turn``  end of an agent turn: agent, step, stop_reason, n_llm_calls, n_tool_calls, n_errors

The evals score this file later, so field names are stable. No secrets and no data rows are ever written.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class Tracer:
    """Append-only JSONL writer that also keeps the events in memory (for the CLI summary)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, type: str, **fields: Any) -> dict[str, Any]:  # noqa: A002 - "type" is the schema name
        with self._lock:
            ev = {
                "seq": len(self.events) + 1,
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "type": type,
            }
            ev.update({k: v for k, v in fields.items() if v is not None})
            self.events.append(ev)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        return ev

    def of_type(self, type: str) -> list[dict[str, Any]]:  # noqa: A002
        return [e for e in self.events if e["type"] == type]


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Read a trace file back (for the CLI and the evals)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
