"""Agent runtime: the tool-calling loop every agent runs through.

What the runtime (not the prompt) enforces:

- **Allowlist.** An agent sees schemas only for its allowed tools, and a call to anything else is rejected
  here
  and returned to the LLM as a tool error. The tool is never executed.
- **Typed arguments.** Tool schemas are generated from each tool's Pydantic input model; arguments are
  validated with that same model. A validation error or a tool exception goes back to the LLM as a short
  message so it can correct itself.
- **Guards** (``limits.agents``): max tool calls per turn, max errors per turn, and an LLM request budget for
  the whole run. When the tool-call limit is hit only the submit tool stays available.
- **Structured answer.** A turn ends when the agent calls its ``submit_*`` tool; the arguments are validated
  against a Pydantic model and then by a deterministic validator whose errors also go back to the LLM.
- **Trace.** Every LLM request and every tool call is written to ``trace.jsonl`` (see ``tracing.py``), and
  every
  executed tool call is recorded in ``RunState.tool_calls`` with the agent's name (by the ``@tool``
  decorator).

Agents receive compact JSON built by the caller from ``RunState.view_for``; tool results shown to the LLM
are the
tool's ``summary`` plus a few scalar fields and short lists, never raw rows.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

import dsagent.tools.charts  # noqa: F401  (importing registers the tools in TOOL_REGISTRY)
import dsagent.tools.chat  # noqa: F401
import dsagent.tools.classification  # noqa: F401
import dsagent.tools.clustering  # noqa: F401
import dsagent.tools.critique  # noqa: F401
import dsagent.tools.explain  # noqa: F401
import dsagent.tools.export  # noqa: F401
import dsagent.tools.features  # noqa: F401
import dsagent.tools.modeling  # noqa: F401
import dsagent.tools.playbooks  # noqa: F401
import dsagent.tools.profiling  # noqa: F401
import dsagent.tools.quality  # noqa: F401
import dsagent.tools.reporting  # noqa: F401
import dsagent.tools.scoring  # noqa: F401
import dsagent.tools.tuning  # noqa: F401
import dsagent.tools.validation  # noqa: F401
from dsagent.agents.tracing import Tracer
from dsagent.core.context import ToolContext
from dsagent.core.outputs import TOOL_REGISTRY, ToolSpec
from dsagent.core.playbooks import Playbook, collect_facts, playbook_block, select_playbooks
from dsagent.core.state import PlaybookLoad, Recovery, RunState, RunWarning
from dsagent.llm import LLMAdapter, LLMUnavailableError
from dsagent.tools.playbooks import PLAYBOOK_TOOLS

logger = logging.getLogger("dsagent.agents.runtime")


# ---- specs ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentSpec:
    """One agent: its name (also its LLM role), its allowlisted tools and its system prompt."""

    name: str
    allowed_tools: tuple[str, ...]
    system_prompt: str
    role: str = ""  # the name situational playbooks use in ``applies_to``; default: ``name``

    @property
    def playbook_role(self) -> str:
        return self.role or self.name


@dataclass
class Submission:
    """The agent's final structured answer, requested as a tool call whose schema is a Pydantic model."""

    name: str
    model: type[BaseModel]
    description: str
    validate: Callable[[Any], list[str]] | None = None  # deterministic checks; errors go back to the LLM


class ToolArgError(ValueError):
    """Raised by an ``arg_hook`` to reject a tool call before it runs; the message goes back to the LLM."""


ArgHook = Callable[[str, dict[str, Any]], dict[str, Any]]


@dataclass
class TurnResult:
    ok: bool
    stop_reason: str  # submitted | max_tool_calls | max_errors | llm_budget | llm_unavailable | timeout
    submitted: Any = None
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    n_errors: int = 0
    output_ids: list[str] = field(default_factory=list)
    error: str | None = None


# ---- schemas ----------------------------------------------------------------------------------------------
_KEEP = {"type", "description", "enum", "const", "minimum", "maximum", "minLength", "maxLength", "format"}


def compact_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema of a Pydantic model, flattened and stripped of titles/defaults to save prompt tokens.

    ``X | None`` becomes just ``X`` (optional fields are simply not in ``required``)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            node = {**defs[node["$ref"].split("/")[-1]], **{k: v for k, v in node.items() if k != "$ref"}}
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            rest = {k: v for k, v in node.items() if k != "anyOf"}
            if len(options) == 1:
                return walk({**options[0], **rest})
            return {"anyOf": [walk(o) for o in options], **{k: v for k, v in rest.items() if k in _KEEP}}
        if "allOf" in node and len(node["allOf"]) == 1:
            return walk({**node["allOf"][0], **{k: v for k, v in node.items() if k != "allOf"}})
        out = {k: v for k, v in node.items() if k in _KEEP}
        if "properties" in node:
            out["properties"] = {k: walk(v) for k, v in node["properties"].items()}
            if node.get("required"):
                out["required"] = list(node["required"])
        if "items" in node:
            out["items"] = walk(node["items"])
        return out

    return walk(schema)


def _first_paragraph(text: str, limit: int = 240) -> str:
    para = " ".join(text.strip().split("\n\n")[0].split())
    return para if len(para) <= limit else para[: limit - 3] + "..."


def tool_schema(name: str, hide: Collection[str] = ()) -> dict[str, Any]:
    """OpenAI-style function schema for a registered tool, generated from its Pydantic input model.

    ``hide`` removes fields the runtime fills in itself (see ``run_turn(fixed_args=...)``), so the LLM neither
    sees nor re-sends them (saves tokens, and the value cannot be wrong)."""
    spec = TOOL_REGISTRY[name]
    params = compact_schema(spec.input_model)
    if hide and "properties" in params:
        params["properties"] = {k: v for k, v in params["properties"].items() if k not in hide}
        if "required" in params:
            params["required"] = [k for k in params["required"] if k not in hide]
            if not params["required"]:
                del params["required"]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": _first_paragraph(spec.description),
            "parameters": params,
        },
    }


def submission_schema(sub: Submission) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": sub.name,
            "description": sub.description,
            "parameters": compact_schema(sub.model),
        },
    }


def call_tool(ctx: ToolContext, agent: AgentSpec, name: str, /, **kwargs: Any):
    """Run a tool directly (no LLM) on behalf of an agent, enforcing that agent's allowlist and recording the
    call under its name. Used for mechanical steps (the deterministic leaderboard, charts, final evaluation).
    ``kwargs`` are the tool's input fields (so the first three parameters are positional-only)."""
    if name not in agent.allowed_tools:
        raise PermissionError(f"{agent.name} is not allowed to use {name}")
    tool_spec = TOOL_REGISTRY[name]
    prev, ctx.agent = ctx.agent, agent.name
    try:
        return tool_spec.fn(ctx, tool_spec.input_model.model_validate(kwargs))
    finally:
        ctx.agent = prev


# ---- what the LLM sees of a tool result -------------------------------------------------------------------
def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, str) and len(v) > 160:
        return v[:157] + "..."
    return v


def _row(item: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in item.items():
        if _scalar(v):
            out[k] = _round(v)
        elif isinstance(v, list) and len(v) <= 6 and all(_scalar(x) for x in v):
            out[k] = v
        elif isinstance(v, dict) and len(v) <= 8 and all(_scalar(x) for x in v.values()):
            out[k] = {kk: _round(vv) for kk, vv in v.items()}
    return out


def compact_result(out: BaseModel, *, max_items: int = 6, max_chars: int = 2400) -> str:
    """Compact JSON of a tool output for the LLM: summary, scalar fields, and the first rows of each list
    (with their list position ``i``, so the agent can cite ``issues[0].metrics.x``). Figures and big nested
    structures are left out; they stay on disk for the UI."""
    view = getattr(out, "llm_view", None)
    if view is not None:  # a tool that chooses itself what the agent sees (chat tools: the citable facts)
        return json.dumps(view(), separators=(",", ":"), ensure_ascii=False, default=str)
    d = out.model_dump(mode="json")
    for items in (max_items, 3, 1):
        res: dict[str, Any] = {"output_id": d.get("output_id"), "summary": d.get("summary")}
        for k, v in d.items():
            if k in ("output_id", "summary", "figure") or k.endswith("_figure"):
                continue
            if _scalar(v):
                res[k] = _round(v)
            elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                res[k] = [{"i": i, **_row(x)} for i, x in enumerate(v[:items])]
                if len(v) > items:
                    res[f"{k}_not_shown"] = len(v) - items
            elif isinstance(v, list) and all(_scalar(x) for x in v):
                res[k] = v[:10]
            elif isinstance(v, dict) and len(v) <= 10 and all(_scalar(x) for x in v.values()):
                res[k] = {kk: _round(vv) for kk, vv in v.items()}
        text = json.dumps(res, separators=(",", ":"), ensure_ascii=False, default=str)
        if len(text) <= max_chars:
            return text
    return text[: max_chars - 20] + '..."truncated"}'


def shrink_result(content: str, max_fields: int = 12) -> str:
    """One-line form of an OLD tool result: its output id and ``summary`` (plus the top-level field names, so
    the agent can still cite ``output_id.field``). Errors and non-JSON messages are just shortened."""
    try:
        d = json.loads(content)
    except ValueError:
        return content if len(content) <= 240 else content[:237] + "..."
    if not isinstance(d, dict) or "output_id" not in d:
        return content if len(content) <= 240 else content[:237] + "..."
    fields = [k for k in d if k not in ("output_id", "summary") and not k.endswith("_not_shown")]
    out: dict[str, Any] = {"output_id": d.get("output_id"), "summary": d.get("summary")}
    if fields:
        out["fields"] = fields[:max_fields]
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


def compact_history(
    messages: list[dict[str, Any]], older: dict[int, str], keep_exchanges: int
) -> list[dict[str, Any]]:
    """The conversation as sent to the LLM: system prompt, task, and the last ``keep_exchanges`` tool
    exchanges (an assistant message with tool calls + their results) in full; the results of all OLDER
    exchanges are replaced by ``older[message index]`` (their one-line form; indexes, not tool-call ids, because providers and fakes may reuse ids). The message structure is
    never changed (a provider needs every tool call answered), only the content of old tool results."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls")]
    if len(starts) <= keep_exchanges:
        return list(messages)  # a snapshot: later appends must not leak into a request already made
    cutoff = starts[-keep_exchanges]  # everything before this index is "old"
    out = []
    for i, m in enumerate(messages):
        if i < cutoff and m["role"] == "tool" and i in older:
            m = {**m, "content": older[i]}
        out.append(m)
    return out


def _short_validation_error(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors()[:4]:
        loc = ".".join(str(p) for p in e["loc"]) or "(root)"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


# ---- the runtime ------------------------------------------------------------------------------------------
class AgentRuntime:
    """Runs one agent turn at a time (tool loop + structured submission) against an LLM adapter."""

    reads_playbooks = True  # False: no model reads the text (autopilot); the selection is only recorded

    def __init__(
        self, llm: LLMAdapter, state: RunState, tracer: Tracer, playbooks: Sequence[Playbook] = ()
    ) -> None:
        self.llm, self.state, self.tracer = llm, state, tracer
        self.playbooks = list(playbooks)  # the situational playbooks the orchestrator may inject
        self.deadline: float | None = None  # time.monotonic() limit of the current step attempt
        self._fixed: dict[str, Any] = {}
        self._hook: ArgHook | None = None

    def _late(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def load_playbooks_for(self, spec: AgentSpec, step: str, ctx: ToolContext) -> str:
        """Evaluate the triggers (code, never a model), record what fired and why, and return the text to add
        to this agent's task."""
        if not self.playbooks:
            return ""
        selected = select_playbooks(
            self.playbooks,
            collect_facts(self.state, ctx.paths),
            spec.playbook_role,
            self.state.orchestrator.playbooks.max_tokens_per_agent,
        )
        for s in selected:
            injected = s.injected and self.reads_playbooks
            note = s.note or ("" if self.reads_playbooks else "autopilot: no model reads playbooks")
            key = (s.playbook.name, spec.playbook_role, step, injected)
            if any((p.name, p.agent, p.step, p.injected) == key for p in self.state.playbooks):
                continue
            load = PlaybookLoad(
                name=s.playbook.name,
                agent=spec.playbook_role,
                step=step,
                injected=injected,
                trigger=s.playbook.trigger.text,
                reasons=s.reasons,
                evidence=s.refs,
                tokens=s.playbook.tokens,
                note=note,
            )
            self.state.playbooks.append(load)
            self.tracer.event(
                "playbook", agent=spec.name, step=step, name=load.name, injected=injected,
                reasons=load.reasons, evidence=[f"{e.output_id}.{e.field}" for e in load.evidence], note=note,
            )  # fmt: skip
        return playbook_block(selected) if self.reads_playbooks else ""

    # ---- helpers ----
    @property
    def limits(self):
        return self.state.limits.agents

    def llm_requests_used(self) -> int:
        return self.llm.usage.requests

    def budget_exhausted(self) -> bool:
        return self.llm_requests_used() >= self.limits.max_llm_requests_per_run

    def _drain_llm_events(self, agent: str, step: str) -> None:
        for raw in self.llm.drain_events():
            ev = dict(raw)
            kind = ev.pop("type")  # retry | fallback | profile_skipped | rate_limit_wait
            self.tracer.event("llm_event", agent=agent, step=step, event=kind, **ev)
            if kind == "fallback":
                msg = (
                    f"{agent}: LLM profile '{ev.get('from')}' failed ({ev.get('error')}); "
                    f"fell back to '{ev.get('to')}'."
                )
                if all(w.message != msg for w in self.state.warnings):
                    self.state.warnings.append(
                        RunWarning(code="LLM_FALLBACK", message=msg, source="dsagent.llm")
                    )
                    if not ev.get("to"):  # nothing left to switch to: the step's policy handles it
                        continue
                    action = f"switched LLM profile from '{ev.get('from')}' to '{ev.get('to')}'"
                    reason = str(ev.get("error") or "the provider failed")[:400]
                    self.state.recoveries.append(
                        Recovery(kind="profile_switch", step=step, agent=agent, action=action, reason=reason)
                    )
                    self.tracer.event(
                        "recovery", recovery="profile_switch", step=step, step_id="", agent=agent,
                        action=action, reason=reason, ok=True,
                    )  # fmt: skip

    def _sync_usage(self) -> None:
        self.state.llm_usage = self.llm.usage.model_dump(exclude={"calls"})

    # ---- the turn ----
    def run_turn(
        self,
        spec: AgentSpec,
        *,
        step: str,
        task: str,
        ctx: ToolContext,
        submission: Submission,
        tools: Sequence[str] | None = None,
        fixed_args: dict[str, Any] | None = None,
        arg_hook: ArgHook | None = None,
    ) -> TurnResult:
        """One agent turn: tool loop until ``submission`` is called with valid arguments, or a guard trips.

        ``fixed_args``: tool-input fields the runtime fills in (and hides from the schema) for every tool that
        has them, e.g. the chosen ``spec`` or ``cv_ref``. ``arg_hook(tool, args) -> args`` may rewrite a
        call's arguments or reject it with ``ToolArgError`` (used to enforce excluded columns in specs).

        Token economy: the LLM sees the system prompt, the task and the last ``history_keep_exchanges`` tool
        exchanges in full; older tool results shrink to their one-line summary; no single tool result exceeds
        ``max_tool_result_tokens``."""
        allowed = tuple(tools) if tools is not None else spec.allowed_tools
        if allowed:  # a turn that uses tools may also look up playbooks; a one-shot turn already has them
            allowed += tuple(t for t in PLAYBOOK_TOOLS if t in spec.allowed_tools and t not in allowed)
        outside = [t for t in allowed if t not in spec.allowed_tools]
        if outside:
            raise ValueError(f"{spec.name} is not allowed to use {outside}")
        missing = [t for t in allowed if t not in TOOL_REGISTRY]
        if missing:
            raise KeyError(f"Unregistered tools in the allowlist: {missing}")
        lim = self.limits
        self._fixed, self._hook = dict(fixed_args or {}), arg_hook
        schemas = [tool_schema(t, hide=self._fixed) for t in allowed]
        sub_schema = submission_schema(submission)
        if block := self.load_playbooks_for(spec, step, ctx):
            task = f"{task}\n\n{block}"
        older: dict[int, str] = {}  # message index -> one-line form of that tool result, used once it is old
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": spec.system_prompt},
            {"role": "user", "content": task},
        ]
        res = TurnResult(ok=False, stop_reason="max_errors")
        prev_agent, ctx.agent = ctx.agent, spec.name
        t_turn = time.perf_counter()
        try:
            for _ in range(lim.max_tool_calls_per_turn + lim.max_errors_per_turn + 3):
                if self._late():
                    res.stop_reason, res.error = "timeout", "the step's time limit was reached"
                    break
                if self.budget_exhausted():
                    res.stop_reason = "llm_budget"
                    res.error = f"LLM request budget of {lim.max_llm_requests_per_run} reached"
                    break
                limit_hit = res.n_tool_calls >= lim.max_tool_calls_per_turn
                offered = [sub_schema] if limit_hit else [*schemas, sub_schema]
                view = compact_history(messages, older, lim.history_keep_exchanges)
                resp = self._llm_call(spec, step, view, offered, res)
                if resp is None:
                    break
                calls = [
                    {
                        "id": tc.get("id") or f"call_{res.n_llm_calls}_{i}",
                        "name": tc.get("name") or "",
                        "arguments": tc.get("arguments") or "{}",
                    }
                    for i, tc in enumerate(resp.tool_calls)
                ]
                # Providers reject an EMPTY text block next to tool calls (Anthropic), so with calls the content is
                # the model's own text or None; a reply without calls is never empty either.
                assistant: dict[str, Any] = {
                    "role": "assistant",
                    "content": (resp.content or None) if calls else (resp.content or "(no reply)"),
                }
                if calls:
                    assistant["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        for c in calls
                    ]
                messages.append(assistant)

                if not calls:
                    # Lenient path: some models answer with the JSON as plain text instead of a tool call.
                    done = self._try_text_submission(resp.content, submission, spec, step, res)
                    if done:
                        res.ok, res.stop_reason, res.submitted = True, "submitted", done
                        break
                    res.n_errors += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Reply only by calling a tool, or call {submission.name} when you are done."
                            ),
                        }
                    )
                    if res.n_errors >= lim.max_errors_per_turn:
                        res.stop_reason = "max_errors"
                        res.error = "the model kept replying without a tool call"
                        break
                    continue

                finished = False
                for c in calls:
                    if finished:
                        messages.append(self._tool_msg(c, "skipped: the turn is already finished."))
                        continue
                    if c["name"] == submission.name:
                        obj, err = self._handle_submit(c, submission, spec, step)
                        if err is None:
                            messages.append(self._tool_msg(c, "ok"))
                            res.ok, res.stop_reason, res.submitted, finished = True, "submitted", obj, True
                        else:
                            res.n_errors += 1
                            messages.append(self._tool_msg(c, f"ERROR: {err}"))
                        continue
                    msg = self._handle_tool(c, allowed, spec, step, ctx, res, limit_hit)
                    messages.append(self._tool_msg(c, msg))
                    older[len(messages) - 1] = shrink_result(msg)
                if res.ok:
                    break
                if res.n_errors >= lim.max_errors_per_turn:
                    res.stop_reason = "max_errors"
                    res.error = "too many invalid or rejected calls"
                    break
            else:  # the loop ran out without a break
                res.error = res.error or "the agent never submitted its answer"
            if (
                not res.ok
                and res.stop_reason == "max_errors"
                and res.n_tool_calls >= lim.max_tool_calls_per_turn
            ):
                res.stop_reason = (
                    "max_tool_calls"  # it used its calls and still did not submit a valid answer
                )
        finally:
            ctx.agent = prev_agent
            self._fixed, self._hook = {}, None
            self._sync_usage()
            self.tracer.event(
                "turn",
                agent=spec.name,
                step=step,
                stop_reason=res.stop_reason,
                ok=res.ok,
                n_llm_calls=res.n_llm_calls,
                n_tool_calls=res.n_tool_calls,
                n_errors=res.n_errors,
                seconds=round(time.perf_counter() - t_turn, 2),
                error=res.error,
            )
        return res

    # ---- one LLM request ----
    def _llm_call(self, spec, step, messages, offered, res: TurnResult):
        t0 = time.perf_counter()
        try:
            resp = self.llm.complete(spec.name, messages, tools=offered)
        except LLMUnavailableError as exc:
            self._drain_llm_events(spec.name, step)
            self.tracer.event(
                "llm", agent=spec.name, step=step, role=spec.name, ok=False,
                error=str(exc)[:300], latency_s=round(time.perf_counter() - t0, 2),
            )  # fmt: skip
            res.stop_reason, res.error = "llm_unavailable", str(exc)[:300]
            return None
        res.n_llm_calls += 1
        self._drain_llm_events(spec.name, step)
        self.tracer.event(
            "llm",
            agent=spec.name,
            step=step,
            role=spec.name,
            ok=True,
            profile=resp.profile,
            model=resp.model,
            latency_s=round(time.perf_counter() - t0, 2),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_hit=resp.cache_hit,
            tokens_in=resp.prompt_tokens,
            tokens_out=resp.completion_tokens,
            cost_usd=round(resp.cost_usd, 6),
            fell_back=resp.fell_back,
            n_tool_calls=len(resp.tool_calls),
        )
        self._sync_usage()
        return resp

    @staticmethod
    def _tool_msg(call: dict[str, Any], content: str) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": call["id"], "name": call["name"], "content": content}

    # ---- a normal tool call ----
    def _handle_tool(self, c, allowed, spec, step, ctx, res: TurnResult, limit_hit: bool) -> str:
        name = c["name"]
        res.n_tool_calls += 1

        def reject(kind: str, msg: str) -> str:
            res.n_errors += 1
            self.tracer.event(
                "tool", agent=spec.name, step=step, tool=name, ok=False, rejected=kind, error=msg[:300]
            )
            return f"ERROR: {msg}"

        if name not in allowed:
            return reject(
                "not_allowed",
                f"tool '{name}' is not available to {spec.name}. Available tools: {', '.join(allowed)}.",
            )
        if self._late():
            return reject("timeout", "the step's time limit was reached; the tool was not run.")
        if limit_hit:
            return reject("call_limit", "tool-call limit reached for this turn; submit your answer now.")
        try:
            args = json.loads(c["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as exc:
            return reject("bad_json", f"arguments are not valid JSON ({exc}). Send a JSON object.")
        tool_spec: ToolSpec = TOOL_REGISTRY[name]
        for key, value in self._fixed.items():  # runtime-owned fields always win over what the LLM sent
            if key in tool_spec.input_model.model_fields:
                args[key] = value
        if self._hook is not None:
            try:
                args = self._hook(name, args)
            except ToolArgError as exc:
                return reject("rejected_by_hook", str(exc))
        try:
            inp = tool_spec.input_model.model_validate(args)
        except ValidationError as exc:
            return reject(
                "invalid_arguments", f"invalid arguments for {name}: {_short_validation_error(exc)}"
            )
        n_before = len(self.state.tool_calls)
        t0 = time.perf_counter()
        try:
            out = tool_spec.fn(ctx, inp)
        except Exception as exc:  # noqa: BLE001 - any tool failure goes back to the LLM as a message
            res.n_errors += 1
            oid = self.state.tool_calls[-1].output_id if len(self.state.tool_calls) > n_before else None
            err = f"{type(exc).__name__}: {exc}"[:300]
            self.tracer.event(
                "tool", agent=spec.name, step=step, tool=name, ok=False, error=err, output_id=oid,
                seconds=round(time.perf_counter() - t0, 3),
            )  # fmt: skip
            return f"ERROR: {name} failed: {err}"
        oid = getattr(out, "output_id", None)
        if oid:
            res.output_ids.append(oid)
        self.tracer.event(
            "tool", agent=spec.name, step=step, tool=name, ok=True, output_id=oid,
            seconds=round(time.perf_counter() - t0, 3),
        )  # fmt: skip
        return compact_result(out, max_chars=4 * self.limits.max_tool_result_tokens)

    # ---- the submit tool ----
    def _handle_submit(self, c, submission: Submission, spec, step) -> tuple[Any, str | None]:
        try:
            args = json.loads(c["arguments"] or "{}")
            obj = submission.model.model_validate(args)
        except ValueError as exc:  # JSONDecodeError and pydantic ValidationError are both ValueErrors
            msg = (
                _short_validation_error(exc) if isinstance(exc, ValidationError) else f"invalid JSON ({exc})"
            )
            return self._submit_failed(spec, step, submission, msg)
        problems = submission.validate(obj) if submission.validate else []
        if problems:
            return self._submit_failed(spec, step, submission, "; ".join(problems[:6]))
        self.tracer.event("submit", agent=spec.name, step=step, name=submission.name, ok=True)
        return obj, None

    def _submit_failed(self, spec, step, submission, msg: str) -> tuple[None, str]:
        self.tracer.event(
            "submit", agent=spec.name, step=step, name=submission.name, ok=False, error=msg[:300]
        )
        return None, f"{submission.name} was rejected: {msg}. Fix it and call {submission.name} again."

    def _try_text_submission(self, content: str | None, submission: Submission, spec, step, res: TurnResult):
        if not content:
            return None
        text = _FENCE_RE.sub("", content.strip())
        if not text.startswith("{"):
            return None
        obj, err = self._handle_submit(
            {"arguments": text, "name": submission.name, "id": "text"}, submission, spec, step
        )
        return obj if err is None else None
