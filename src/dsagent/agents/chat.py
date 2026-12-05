"""The Chat agent (Phase 9): a conversational front end over runs. It is not a pipeline specialist: it starts
runs, answers questions about them and requests what-if runs, through a small tool allowlist.

What code (not the prompt) guarantees:

- **Grounding.** A reply is accepted only if every ``{{ref:...}}`` placeholder resolves to a tool output (of the
  run being discussed, or of a chat tool in this conversation) and the text contains no bare number. A rejected
  reply goes back to the model; if it never produces a grounded one, the user is told so.
- **Confirmation.** ``start_run`` refuses a target the user has not named or confirmed, and at most
  ``MAX_QUESTIONS`` clarifying questions are asked before a run.
- **Guardrails.** The tools cannot lift a policy exclusion and never read a held-out test split (see
  ``dsagent.tools.chat``). No rows of data enter a prompt.
- **Autopilot.** With the no-LLM profile there is no chat: ``ChatDisabled``.

History is one JSON line per message in ``<home>/chat.jsonl`` (``home`` is the run folder once there is a run);
the chat tools' outputs are in ``<home>/chat/outputs``.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.auditor import prose_problems
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission
from dsagent.agents.tracing import Tracer
from dsagent.core.config import RunLimits, load_limits
from dsagent.core.context import ToolContext
from dsagent.core.loading import load_dataset
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.refs import PLACEHOLDER_RE, RefError, RefResolver, _ref_from_match, format_with
from dsagent.core.state import DatasetMeta, RunState, load_state, utcnow
from dsagent.llm import LLMAdapter
from dsagent.tools.chat import CHAT_ENV, ChatBackend, ChatEnv, exclusions, run_condition, run_facts
from dsagent.tools.critique import names_for_run

logger = logging.getLogger("dsagent.agents.chat")

CHAT = "chat"
CHAT_TOOLS: tuple[str, ...] = (
    "inspect_dataset",
    "suggest_targets",
    "start_run",
    "get_run_status",
    "explain_finding",
    "compare_runs",
    "what_if",
)
BEFORE_RUN_TOOLS = ("inspect_dataset", "suggest_targets", "start_run")
AFTER_RUN_TOOLS = (
    "get_run_status",
    "explain_finding",
    "compare_runs",
    "what_if",
    "inspect_dataset",
    "start_run",
)
CHAT_FILE = "chat.jsonl"
CHAT_OUTPUT_START = 9000  # chat tool output ids start here, so they never collide with a run's ids
MAX_QUESTIONS = 2
HISTORY_MESSAGES = 6
HISTORY_CHARS = 420
DISABLED_REASON = (
    "Chat is off in Autopilot mode: Autopilot runs a fixed recipe with no AI model, so nothing can read or answer "
    "messages. Pick an AI profile to chat."
)

SYSTEM_PROMPT = f"""You are the Chat assistant of a data-science workbench. You talk with a business user about \
their data and runs. You work ONLY through your tools and what is shown to you; you never calculate, estimate or \
remember numbers.

Numbers (rows, scores, shares, thresholds) may appear in a reply ONLY as placeholders copied from the facts or \
tool results: {{{{ref:<output_id>.<path>}}}}, with |pct for shares, rates, recall and precision, |round2 or |int \
otherwise. Never type a digit yourself, not even to repeat the user's number (say "your recall target"). Column \
names are plain text. If the answer is not in the facts or tool results, say that you do not have it, and offer \
to run what would produce it (what_if, compare_runs, a new run). Never guess.

Before starting a run: if the user named the column to predict, or clearly asked for segments / groups, start it \
at once with start_run. If the target or task is ambiguous, look (inspect_dataset or suggest_targets) and ask ONE \
short question such as "Is 'Churn' the column you want to predict?" (kind "question"; at most {MAX_QUESTIONS} \
questions in all). After start_run, reply with kind "plan": ONE line saying what will be done, such as "Grouping your rows into \
segments now." or "Predicting <target> now.". Name no other column: you do not know which ones the run will \
use or leave out (its own checks decide).

After a run: answer from the facts shown; use get_run_status, explain_finding or compare_runs for more. For \
"what happens without X / with another metric / at another threshold" use what_if (a new run; the original is \
not changed) and say it has started (kind "plan"). Columns excluded by policy cannot be brought back from chat: \
say that the review step with a written reason is needed. Be brief and plain: at most four short sentences, and \
never name your tools.

Finish every reply by calling submit_reply."""

CHAT_SPEC = AgentSpec(name=CHAT, allowed_tools=CHAT_TOOLS, system_prompt=SYSTEM_PROMPT)


class ChatDisabled(RuntimeError):
    """No chat in this mode; the message says why."""


class ChatReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["answer", "question", "plan", "cannot"]
    text: str = Field(max_length=900, description="The reply. Numbers only as {{ref:...}} placeholders.")


class ChatMessage(BaseModel):
    """One line of ``chat.jsonl``. ``text`` keeps the placeholders; ``parts`` is the resolved form for display."""

    model_config = ConfigDict(extra="forbid")

    id: str
    ts: str
    role: Literal["user", "assistant"]
    kind: str = "message"  # message | answer | question | plan | cannot | error
    text: str
    parts: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[dict[str, Any]] = Field(default_factory=list)
    llm_requests: int = 0
    tokens: int = 0
    cost_usd: float = 0.0


# ---- persistence -----------------------------------------------------------------------------------------
def chat_paths(home: Path) -> RunPaths:
    """Where the chat tools' outputs live: ``<home>/chat/outputs``."""
    return RunPaths(run_id="chat", root=home)


def history(home: Path) -> list[ChatMessage]:
    f = Path(home) / CHAT_FILE
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(ChatMessage.model_validate_json(line))
            except ValueError:
                logger.warning("skipping an unreadable chat line in %s", f)
    return out


def append(home: Path, message: ChatMessage) -> None:
    Path(home).mkdir(parents=True, exist_ok=True)
    with (Path(home) / CHAT_FILE).open("a", encoding="utf-8") as fh:
        fh.write(message.model_dump_json() + "\n")


def move_conversation(source: Path, target: Path) -> None:
    """Carry a pre-run conversation (messages and tool outputs) into the folder of the run it started."""
    target.mkdir(parents=True, exist_ok=True)
    if (source / CHAT_FILE).exists():
        shutil.copyfile(source / CHAT_FILE, target / CHAT_FILE)
    outputs = chat_paths(source).outputs_dir
    if outputs.is_dir():
        shutil.copytree(outputs, chat_paths(target).outputs_dir, dirs_exist_ok=True)


def _message(role: str, text: str, **kw: Any) -> ChatMessage:
    return ChatMessage(
        id=uuid.uuid4().hex[:10], ts=utcnow().isoformat(timespec="seconds"), role=role, text=text, **kw
    )


# ---- grounding -------------------------------------------------------------------------------------------
class ChatResolver(RefResolver):
    """Resolves a reply's placeholders against this conversation's tool outputs and the discussed run's."""

    def __init__(self, home: Path, run_paths: RunPaths | None, state: RunState | None) -> None:
        super().__init__(run_paths or chat_paths(home), state)
        self.chat = chat_paths(home)

    def _doc(self, output_id: str) -> dict[str, Any]:
        number = output_id.rsplit("-", 1)[-1]
        if number.isdigit() and int(number) > CHAT_OUTPUT_START:
            try:
                doc = load_output(self.chat, output_id)
            except FileNotFoundError:
                raise RefError(f"no tool output {output_id!r} in this conversation") from None
            if not doc["record"]["ok"]:
                raise RefError(f"tool output {output_id!r} is a failed call and has no data")
            return doc
        if self.state is None:
            raise RefError(f"no tool output {output_id!r} in this conversation")
        return super()._doc(output_id)

    def parts(self, text: str) -> list[dict[str, Any]]:
        """The resolved reply as text pieces and reference chips (value + the evidence it opens)."""
        out: list[dict[str, Any]] = []
        pos = 0
        for m in PLACEHOLDER_RE.finditer(text):
            if m.start() > pos:
                out.append({"type": "text", "text": text[pos : m.start()]})
            ref = _ref_from_match(m)
            doc = self._doc(ref.output_id)
            value = format_with(self.value(ref), ref.fmt)
            out.append(
                {
                    "type": "ref",
                    "value": value,
                    "output_id": ref.output_id,
                    "field": ref.field,
                    "tool": doc["record"]["tool"],
                    "summary": str((doc.get("output") or {}).get("summary", ""))[:400],
                }
            )
            pos = m.end()
        if pos < len(text):
            out.append({"type": "text", "text": text[pos:]})
        return out


def reply_problems(
    reply: ChatReply, env: ChatEnv, resolver: ChatResolver, names: list[str], questions: int
) -> list[str]:
    """Every reason a reply is not acceptable (empty = accepted)."""
    run_ids = [a["run_id"] for a in env.actions] + ([env.run_id] if env.run_id else [])
    problems = prose_problems(reply.text, "reply", resolver, [*names, *run_ids])
    if not reply.text.strip():
        problems.append("the reply is empty")
    prose = PLACEHOLDER_RE.sub(" ", reply.text)  # output ids inside placeholders carry tool names
    if named := [t for t in CHAT_TOOLS if "_" in t and t in prose]:
        problems.append(f"do not name tools ({', '.join(named)}); say what you can do in plain words")
    if reply.kind == "question":
        if "?" not in reply.text:
            problems.append('a reply of kind "question" must ask a question')
        if env.run_id is None and questions >= MAX_QUESTIONS:
            problems.append(
                f"{MAX_QUESTIONS} clarifying questions were already asked: do not ask more; act on the answers "
                "(start_run) or say plainly what is missing (kind cannot)"
            )
    if env.actions:
        if reply.kind != "plan":
            problems.append('a run was started: reply with kind "plan"')
        if "\n" in reply.text.strip():
            problems.append("the plan must be one line")
    elif reply.kind == "plan":
        problems.append('kind "plan" is only for a reply that started a run (start_run or what_if)')
    return problems


# ---- the turn --------------------------------------------------------------------------------------------
@dataclass
class _Session:
    """What the runtime needs in place of a RunState: limits, and sinks for warnings / usage."""

    limits: RunLimits
    warnings: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    llm_usage: dict | None = None


def _limits() -> RunLimits:
    base = load_limits()
    agents = base.agents.model_copy(
        update={
            "max_tool_calls_per_turn": 5,
            "max_errors_per_turn": 4,
            "max_llm_requests_per_run": 10,
            "max_tool_result_tokens": 900,
        }
    )
    return base.model_copy(update={"agents": agents})


def _clip(text: str) -> str:
    if len(text) <= HISTORY_CHARS:
        return text
    cut = text[:HISTORY_CHARS]
    if cut.rfind("{{") > cut.rfind("}}"):  # never leave half a placeholder
        cut = cut[: cut.rfind("{{")]
    return cut + "..."


def chat_task(
    message: str, earlier: list[ChatMessage], env: ChatEnv, state: RunState | None, paths: RunPaths | None
) -> str:
    """The compact prompt of one chat turn: what is being discussed, the last messages, the new one."""
    lines: list[str] = []
    if env.dataset is not None:
        cols = ", ".join(f"{c.name} ({c.semantic_type})" for c in env.dataset.columns[:40])
        lines.append(f"DATASET {env.dataset.filename}; columns: {cols}")
    else:
        lines.append("No dataset is attached.")
    if state is None or paths is None:
        asked = sum(1 for m in earlier if m.role == "assistant" and m.kind == "question")
        lines.append(f"No run yet. Clarifying questions asked so far: {asked} of {MAX_QUESTIONS}.")
    else:
        task = (
            "clustering (no target)"
            if state.is_clustering
            else f"predict {state.dataset.target} ({state.dataset.task_type})"
        )
        lines.append(
            f"RUN {state.run_id} is {run_condition(state, paths)}: {task}. Goal: {state.goal.text}"
            + (
                f" This is a what-if of run {state.parent_run_id}: {state.whatif}."
                if state.parent_run_id
                else ""
            )
        )
        if state.segments:
            lines.append("Segments: " + "; ".join(f"{s.cluster} = {s.name}" for s in state.segments))
        why = exclusions(state)
        if why:
            lines.append(
                "Excluded columns: "
                + " | ".join(
                    f"{x['column']} (by {x['by']}): {x['reason'][:220]}"
                    if len(x["reason"]) <= 220
                    else f"{x['column']} (by {x['by']})"
                    for x in why[:6]
                )
            )
        facts = run_facts(state, paths)
        if facts:
            lines.append("FACTS you may quote (copy the placeholder):")
            shown = facts if state.is_clustering else facts[:32]  # a clustering list is already budgeted
            lines += [f"- {f.label}: {f.ref} (now {str(f.value)[:200]})" for f in shown]
        if state.findings:
            lines.append(
                "Findings (explain_finding for details): "
                + "; ".join(f"{f.id} [{f.severity}] {f.title[:90]}" for f in state.findings[:14])
            )
    if earlier:
        lines.append("Conversation so far:")
        lines += [f"{m.role}: {_clip(m.text)}" for m in earlier[-HISTORY_MESSAGES:]]
    lines.append(f"user: {message}")
    lines.append("Reply (call tools if needed, then submit_reply).")
    return "\n".join(lines)


def _load_data(data_path: Path | None, limits: RunLimits) -> tuple[pl.DataFrame, DatasetMeta | None]:
    if data_path is None or not Path(data_path).exists():
        return pl.DataFrame(), None
    loaded = load_dataset(data_path, limits=limits)
    return loaded.df, loaded.dataset


def chat_turn(
    home: str | Path,
    message: str,
    *,
    llm: LLMAdapter,
    runs_root: str | Path,
    run_id: str | None = None,
    data_path: str | Path | None = None,
    backend: ChatBackend | None = None,
) -> ChatMessage:
    """One user message -> one grounded assistant reply, both appended to ``<home>/chat.jsonl``.

    ``run_id``: the run being discussed. Before a run, ``data_path`` is the uploaded file. Its rows are only ever
    seen by tools."""
    if llm.config.profiles[llm.config.active_profile].is_offline_recipe:
        raise ChatDisabled(DISABLED_REASON)
    home, runs_root = Path(home), Path(runs_root)
    limits = _limits()
    state = paths = None
    if run_id is not None:
        state = load_state(run_id, runs_root)
        if state.mode == "autopilot":
            raise ChatDisabled(DISABLED_REASON)
        paths = RunPaths.for_run(run_id, runs_root)
        df, dataset = pl.DataFrame(), state.dataset  # the discussed run's data is never loaded into the chat
    else:
        df, dataset = _load_data(Path(data_path) if data_path else None, limits)

    earlier = history(home)
    user = _message("user", message.strip())
    env = ChatEnv(
        runs_root=runs_root,
        run_id=run_id,
        dataset=dataset,
        user_messages=[m.text for m in earlier if m.role == "user"] + [user.text],
        last_assistant=next((m.text for m in reversed(earlier) if m.role == "assistant"), ""),
        backend=backend,
    )
    own = chat_paths(home)
    own.outputs_dir.mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(
        df=df, scope="pre_split", columns=list(dataset.columns) if dataset else [], limits=limits,
        seed=limits.seed, agent=CHAT, paths=own,
    )  # fmt: skip
    ctx._counter = CHAT_OUTPUT_START + len(list(own.outputs_dir.glob("*.json")))
    ctx.cache[CHAT_ENV] = env
    append(home, user)

    resolver = ChatResolver(home, paths, state)
    names = [c.name for c in dataset.columns] if dataset else []
    if state is not None and paths is not None:
        names += names_for_run(state, paths)
    questions = sum(1 for m in earlier if m.role == "assistant" and m.kind == "question")
    session = _Session(limits)
    runtime = AgentRuntime(llm, session, Tracer(home / "chat" / "trace.jsonl"))  # type: ignore[arg-type]
    tools = AFTER_RUN_TOOLS if state is not None else BEFORE_RUN_TOOLS
    if df.width == 0:
        tools = tuple(t for t in tools if t != "suggest_targets")
    before = (llm.usage.requests, llm.usage.prompt_tokens + llm.usage.completion_tokens, llm.usage.cost_usd)
    res = runtime.run_turn(
        CHAT_SPEC,
        step=CHAT,
        task=chat_task(user.text, earlier, env, state, paths),
        ctx=ctx,
        submission=Submission(
            name="submit_reply",
            model=ChatReply,
            description="Send the reply to the user. Call once.",
            validate=lambda r: reply_problems(r, env, resolver, names, questions),
        ),
        tools=tools,
    )
    usage = dict(
        llm_requests=llm.usage.requests - before[0],
        tokens=llm.usage.prompt_tokens + llm.usage.completion_tokens - before[1],
        cost_usd=round(llm.usage.cost_usd - before[2], 6),
    )
    if res.ok:
        reply: ChatReply = res.submitted
        answer = _message(
            "assistant", reply.text.strip(), kind=reply.kind, parts=resolver.parts(reply.text.strip()),
            actions=env.actions, **usage,
        )  # fmt: skip
    else:
        text = _fallback(env, res.stop_reason)
        answer = _message(
            "assistant", text, kind="plan" if env.actions else "error",
            parts=[{"type": "text", "text": text}], actions=env.actions, **usage,
        )  # fmt: skip
    append(home, answer)
    return answer


def _fallback(env: ChatEnv, why: str) -> str:
    """What the user sees when no grounded reply was produced. Written by code; contains no numbers."""
    if env.actions:
        a = env.actions[-1]
        if a["type"] == "run_started":
            what = (
                "grouping the rows into segments"
                if a["task"] == "clustering"
                else f"predicting {a['target']}"
            )
            return f"I started the run: {what}."
        return "I started the what-if run; the original run is unchanged."
    if why == "llm_unavailable":
        return "The AI model could not be reached. Check the profile and its API key, then try again."
    return (
        "I could not give an answer in which every number comes from a tool result, so I am not showing one. "
        "Please ask in another way, or open the run's report."
    )
