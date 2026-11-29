"""Tool-output persistence: the ``@tool`` decorator.

Every tool is a function ``fn(ctx: ToolContext, inp: InputModel) -> OutputModel``.
Decorating it with ``@tool``:

- registers it in ``TOOL_REGISTRY`` (name, input model, output model, docstring) so the agent runtime can
  later generate tool schemas and enforce per-agent allowlists,
- assigns an ``output_id`` (``<tool>-<nnn>``) and stamps it on the output,
- writes ``runs/<run_id>/outputs/<output_id>.json`` with ``{record, input, output}`` when the context belongs
  to a run, and appends a ``ToolCallRecord`` to ``state.tool_calls`` (and re-saves ``state.json``),
- records failures (``ok=False``) before re-raising.

Without a run (``ToolContext.from_frame``) nothing is written, so tools stay trivially testable.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import math
import time
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from dsagent.core.context import ToolContext
from dsagent.core.paths import RunPaths
from dsagent.core.state import ToolCallRecord, save_state, utcnow

logger = logging.getLogger("dsagent.core.outputs")


class ToolInput(BaseModel):
    """Base class for tool inputs (strict: unknown fields are rejected)."""

    model_config = ConfigDict(extra="forbid")


class ToolOutput(BaseModel):
    """Base class for tool outputs.

    ``summary`` is the short string agents read; every other field is full detail for the UI and report.
    ``output_id`` is stamped by ``@tool``.
    """

    model_config = ConfigDict(extra="forbid")

    summary: str
    output_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    description: str


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def finite(x: Any) -> float | None:
    """Float for JSON: NaN/inf -> None."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def input_hash(inp: BaseModel) -> str:
    return hashlib.sha256(inp.model_dump_json().encode("utf-8")).hexdigest()[:16]


def _write_output(paths: RunPaths, record: ToolCallRecord, inp: BaseModel, out: BaseModel | None) -> None:
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "record": json.loads(record.model_dump_json()),
        "input": json.loads(inp.model_dump_json()),
        "output": json.loads(out.model_dump_json()) if out is not None else None,
    }
    (paths.outputs_dir / f"{record.output_id}.json").write_text(
        json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def load_output(paths: RunPaths, output_id: str) -> dict[str, Any]:
    """Read back a saved ``{record, input, output}`` document."""
    return json.loads((paths.outputs_dir / f"{output_id}.json").read_text(encoding="utf-8"))


def tool(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a tool and make it persist its output and a ToolCallRecord automatically."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__
        hints = typing.get_type_hints(fn)
        params = list(inspect.signature(fn).parameters)
        in_model, out_model = hints[params[1]], hints["return"]

        @functools.wraps(fn)
        def wrapper(ctx: ToolContext, inp: BaseModel) -> Any:
            oid = ctx.next_output_id(tool_name)
            started, t0 = utcnow(), time.perf_counter()
            ihash = input_hash(inp)
            out = None
            err: str | None = None
            outer_oid, ctx.current_output_id = ctx.current_output_id, oid
            try:
                out = fn(ctx, inp)
                out = out.model_copy(update={"output_id": oid})
                return out
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                ctx.current_output_id = outer_oid
                record = ToolCallRecord(
                    output_id=oid,
                    tool=tool_name,
                    agent=ctx.agent,
                    input_hash=ihash,
                    started_at=started,
                    seconds=round(time.perf_counter() - t0, 4),
                    ok=err is None,
                    error=err,
                )
                if ctx.state is not None:
                    ctx.state.tool_calls.append(record)
                if ctx.paths is not None:
                    _write_output(ctx.paths, record, inp, out)
                    if ctx.state is not None:
                        save_state(ctx.state, ctx.paths.root)
                logger.info(
                    "tool %s -> %s (%s, %.2fs)",
                    tool_name,
                    oid,
                    "ok" if err is None else "FAILED",
                    record.seconds,
                )

        TOOL_REGISTRY[tool_name] = ToolSpec(tool_name, wrapper, in_model, out_model, inspect.getdoc(fn) or "")
        wrapper.tool_name = tool_name  # type: ignore[attr-defined]
        return wrapper

    return deco
