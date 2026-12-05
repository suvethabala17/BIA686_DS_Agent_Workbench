"""Service layer: the thin API the UI calls (and a future FastAPI backend can reuse).

The UI imports THIS module only, never agent internals. Everything returned is plain data (Pydantic models or
dicts) built from ``runs/<id>/state.json``, ``trace.jsonl`` and the saved tool outputs. Nothing here
calculates a statistic: numbers are copied from tool outputs or resolved from ``{{ref:...}}`` placeholders,
and text is only formatted.

Main calls::

    run_id  = start_run(data_path, goal, target=None, profile="claude_dev")   # runs the graph in a thread
    status  = get_status(run_id)       # current stage, tool feed, tokens / cost so far
    results = load_results(run_id)     # everything the results tabs show
    list_runs(), list_evals(), load_eval(eval_id)

Where things live: runs in ``$DSAGENT_RUNS_DIR`` (default ``./runs``), eval runs in
``evals/results/<eval_id>/runs/``. A run is addressed by its id (``20261121-...``), or, for an eval run, by
``eval:<eval_id>/<run_id>`` (``run_key``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents import chat as chat_agent
from dsagent.agents.graph import make_llm, run_agents
from dsagent.agents.tracing import read_trace
from dsagent.agents.whatif import FINISHED as WHATIF_FINISHED
from dsagent.agents.whatif import run_what_if
from dsagent.core.config import RunLimits, default_runs_root
from dsagent.core.display import family_label, name_families
from dsagent.core.loading import SUPPORTED_SUFFIXES
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefError, RefResolver
from dsagent.core.state import RunState, new_run_id
from dsagent.evals.benchmarks import DEFAULT_DIR as BENCHMARK_DIR
from dsagent.evals.benchmarks import load_manifest
from dsagent.llm import LLMAdapter, load_llm_config
from dsagent.tools.chat import WhatIfChange, what_if_problems
from dsagent.tools.features import FeatureSpec

logger = logging.getLogger("dsagent.service")

DEFAULT_EVALS_ROOT = Path("evals") / "results"
STATUS_FILE = "status.json"
UPLOADS_DIR = "_uploads"
CHAT_DIR = "_chat"  # conversations that have not started a run yet
DONE_REASONS = ("all runnable steps are done", WHATIF_FINISHED)

# One-line cost / speed hints for the profile picker (the models themselves come from config/llm.yaml).
PROFILE_HINTS: dict[str, str] = {
    "autopilot": "Free, fixed recipe: the same deterministic steps every time. No AI, no API key.",
    "claude_dev": "Claude Haiku for every agent. About 2 cents and 2-3 minutes per run. Recommended.",
    "claude": "Principal and Critic on Sonnet, specialists on Haiku. Best quality, ~4x the cost (7 cents).",
    "backup": "Gemini free tier. Free, but rate-limited and slower (3-5 minutes); may fail on long runs.",
    "dev": "Groq free tier. Free, but tight token limits (8k tokens/min); often rate-limited.",
    "offline": "Local Ollama model. No key or cost, but very slow on this CPU and weaker at tool use.",
}
UI_PROFILES = ("autopilot", "claude_dev", "claude", "backup", "dev")

# The agent timeline, in order: (stage id, label, graph nodes, plan step kinds that belong to it)
STAGES: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    ("plan", "Principal: plan", ("intake", "principal_plan"), ()),
    ("audit", "Data Auditor", ("data_auditor",), ("profile", "quality")),
    ("review", "Principal: review", ("principal_review", "human_review"), ()),
    ("features", "Feature Engineer", ("feature_engineer",), ("features",)),
    ("models", "Model Builder", ("model_builder",), ("cluster", "modeling", "tuning")),
    ("explain", "Explainer", ("explainer",), ("explain",)),
    ("critic", "Critic", ("critic",), ("critique",)),
    ("final", "Final evaluation", ("final_evaluation",), ("final_evaluation",)),
    ("report", "Report", ("report",), ("report",)),
]
STAGE_OF_NODE = {n: sid for sid, _, nodes, _ in STAGES for n in nodes}
AGENT_LABELS = {
    "principal": "Principal",
    "data_auditor": "Data Auditor",
    "feature_engineer": "Feature Engineer",
    "model_builder": "Model Builder",
    "explainer": "Explainer",
    "critic": "Critic",
    "policy": "Policy (code)",
    "user": "Reviewer (human)",
}


class ServiceError(RuntimeError):
    """A request the service cannot honour (bad file, unknown run, a run already in progress...)."""


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ======================================================================================================
# configuration: where things live
# ======================================================================================================
@dataclass
class _Config:
    runs_root: Path | None = None
    evals_root: Path | None = None
    data_dir: Path | None = None


_CFG = _Config()


def configure(
    *, runs_root: str | Path | None = None, evals_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> None:  # fmt: skip
    """Override where runs, eval results and benchmark data are looked up (tests; alternative deployments)."""
    _CFG.runs_root = Path(runs_root) if runs_root is not None else _CFG.runs_root
    _CFG.evals_root = Path(evals_root) if evals_root is not None else _CFG.evals_root
    _CFG.data_dir = Path(data_dir) if data_dir is not None else _CFG.data_dir


def runs_root() -> Path:
    return _CFG.runs_root or default_runs_root()


def evals_root() -> Path:
    return _CFG.evals_root or DEFAULT_EVALS_ROOT


def benchmark_dir() -> Path:
    return _CFG.data_dir or BENCHMARK_DIR


def _locate(run_id: str) -> tuple[Path, str]:
    """``(runs_root, bare_run_id)`` for a plain id or an ``eval:<eval_id>/<run_id>`` key."""
    if run_id.startswith("eval:"):
        eval_id, _, rid = run_id[5:].partition("/")
        if not rid:
            raise ServiceError(f"bad run key {run_id!r}; expected eval:<eval_id>/<run_id>")
        return evals_root() / eval_id / "runs", rid
    return runs_root(), run_id


def _paths(run_id: str) -> RunPaths:
    root, rid = _locate(run_id)
    paths = RunPaths.for_run(rid, root)
    if not paths.state_json.exists() and not (paths.dir / STATUS_FILE).exists():
        raise ServiceError(f"unknown run {run_id!r}")
    return paths


# ======================================================================================================
# data intake helpers for the UI
# ======================================================================================================
class ColumnInfo(_M):
    name: str
    dtype: str


class DatasetPreview(_M):
    path: str
    n_columns: int
    n_rows_read: int  # rows actually read to get the schema (a CSV is only sampled for this)
    columns: list[ColumnInfo]


def dataset_columns(path: str | Path) -> DatasetPreview:
    """Column names and types of a CSV / Parquet / Excel file (fills the target dropdown). Reads the schema
    and a small sample only; it never gives rows to an agent."""
    p = Path(path)
    if not p.exists():
        raise ServiceError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ServiceError(f"unsupported file type {suffix!r}; use CSV, Parquet or Excel")
    try:
        if suffix == ".parquet" or suffix == ".pq":
            df = pl.scan_parquet(p).head(1000).collect()
        elif suffix in (".xlsx", ".xls", ".xlsm"):
            df = pl.read_excel(p)
        else:
            df = pl.read_csv(
                p, n_rows=5000, infer_schema_length=2000, separator="\t" if suffix == ".tsv" else ",",
                encoding="utf8-lossy",
            )  # fmt: skip
    except pl.exceptions.NoDataError as exc:
        raise ServiceError(f"could not read {p.name}: the file is empty") from exc
    except Exception as exc:  # noqa: BLE001
        reason = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
        raise ServiceError(
            f"could not read {p.name}. Check that it really is a {suffix} table with one header row. "
            f"({reason})"
        ) from exc
    cols = [ColumnInfo(name=n, dtype=str(t)) for n, t in df.schema.items()]
    return DatasetPreview(path=str(p), n_columns=len(cols), n_rows_read=df.height, columns=cols)


def save_upload(filename: str, data: bytes) -> Path:
    """Store an uploaded file under ``<runs_root>/_uploads`` and return its path."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ServiceError(f"unsupported file type {suffix!r}; use CSV, Parquet or Excel")
    folder = runs_root() / UPLOADS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(filename).name)
    dest = folder / f"{uuid.uuid4().hex[:8]}_{safe}"
    dest.write_bytes(data)
    return dest


class BenchmarkInfo(_M):
    name: str
    path: str
    description: str
    target: str | None  # None: a clustering benchmark
    task_type: str
    time_column: str | None
    n_rows: int
    suggested_goal: str


def list_benchmarks() -> list[BenchmarkInfo]:
    """The built-in demo datasets (with planted problems), if ``data/benchmarks`` exists."""
    d = benchmark_dir()
    if not (d / "manifest.json").exists():
        return []
    out = []
    for b in load_manifest(d).datasets:
        verb = "predict" if b.task_type != "regression" else "estimate"
        goal = b.goal or (
            "group the rows into segments"
            if b.target is None
            else f"{verb} {b.target} and tell me what drives it"
        )
        out.append(
            BenchmarkInfo(
                name=b.name,
                path=str(d / b.file),
                description=b.description,
                target=b.target,
                task_type=b.task_type,
                time_column=b.time_column,
                n_rows=b.n_rows,
                suggested_goal=goal,
            )
        )
    return out


class ProfileInfo(_M):
    name: str
    hint: str
    models: str
    key_env: str | None
    key_set: bool
    default: bool


def list_profiles() -> list[ProfileInfo]:
    """Selectable LLM profiles with a cost/speed hint. Whether a key is SET is reported, never its value."""
    _load_env()
    cfg = load_llm_config()
    out = []
    for name in UI_PROFILES:
        prof = cfg.profiles.get(name)
        if prof is None:
            continue
        provider = cfg.providers.get(prof.provider)
        env = prof.requires_env or (provider.api_key_env if provider else None)
        models = sorted({prof.default.model} | {m.model for m in prof.roles.values()})
        if prof.is_offline_recipe:
            models = []
        out.append(
            ProfileInfo(
                name=name,
                hint=PROFILE_HINTS.get(name, ""),
                models=", ".join(m.split("/")[-1] for m in models),
                key_env=env,
                key_set=bool(os.environ.get(env)) if env else True,
                default=name == cfg.active_profile,
            )
        )
    return out


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()  # fills os.environ only; values are never printed or logged
    except Exception:  # noqa: BLE001
        pass


# ======================================================================================================
# starting a run in the background
# ======================================================================================================
@dataclass
class _Job:
    run_id: str
    thread: threading.Thread
    started: float = field(default_factory=time.time)
    error: str | None = None
    finished: bool = False


_JOBS: dict[str, _Job] = {}
_JOBS_LOCK = threading.Lock()


def _write_status(paths: RunPaths, **fields: Any) -> None:
    paths.dir.mkdir(parents=True, exist_ok=True)
    f = paths.dir / STATUS_FILE
    cur: dict[str, Any] = {}
    if f.exists():
        try:
            cur = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cur = {}
    cur.update(fields)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    for attempt in range(40):
        try:
            os.replace(tmp, f)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def active_run() -> str | None:
    """The id of the run currently executing in this process, if any."""
    with _JOBS_LOCK:
        for j in _JOBS.values():
            if j.thread.is_alive():
                return j.run_id
    return None


def start_run(
    data_path: str | Path,
    goal: str,
    target: str | None = None,
    profile: str = "claude_dev",
    *,
    time_column: str | None = None,
    metric: str | None = None,
    llm: LLMAdapter | None = None,
    limits: RunLimits | None = None,
    enable_cache: bool | None = None,
    allow_concurrent: bool = False,
    review_decisions: bool = False,
    task: str | None = None,
) -> str:
    """Start the agent graph in a background thread and return the run id immediately. The run is stored under
    the configured runs root (``configure(runs_root=...)`` / ``$DSAGENT_RUNS_DIR``).

    ``review_decisions``: pause after the Principal's review until a person approves / overrides the decisions
    (``get_review`` / ``submit_review``); the status is then ``awaiting_review``.
    ``task="clustering"``: no target; group the rows into segments (also detected from the goal's words).
    ``llm`` (an adapter around a fake completion) and ``limits`` are for tests. One run at a time by default:
    this machine has two CPU threads to spare (``n_jobs=2``)."""
    path = Path(data_path)
    if not path.exists():
        raise ServiceError(f"data file not found: {path}")
    if not goal or not goal.strip():
        raise ServiceError("please state a goal")
    if task not in (None, "prediction", "clustering"):
        raise ServiceError(f"unknown task {task!r}; use 'prediction' or 'clustering'")
    if task == "clustering" and target:
        raise ServiceError("clustering has no target column; leave the target empty")
    cfg = load_llm_config()
    if llm is None and profile not in cfg.profiles:
        raise ServiceError(f"unknown profile {profile!r}; known: {sorted(cfg.profiles)}")
    if not allow_concurrent and (busy := active_run()):
        raise ServiceError(f"run {busy} is still in progress; wait for it to finish")
    _load_env()
    root = runs_root()
    run_id = new_run_id()
    paths = RunPaths.for_run(run_id, root).ensure()
    # whether LLM responses may come from the response cache (the adapter's own rule); False = a fresh run
    cache_on = llm is None and (cfg.cache.enabled if enable_cache is None else bool(enable_cache))
    _write_status(
        paths,
        state="running",
        run_id=run_id,
        started_at=datetime.now(UTC).isoformat(),
        profile=profile,
        goal=goal.strip(),
        data=path.name,
        target=target,
        llm_cache=cache_on,
        review_decisions=review_decisions,
    )

    def go():
        return run_agents(
            path,
            goal.strip(),
            target=target or None,
            metric=metric,
            time_column=time_column,
            profile=profile,
            runs_root=root,
            run_id=run_id,
            llm=llm,
            limits=limits,
            enable_cache=enable_cache,
            review_decisions=review_decisions,
            task="clustering" if task == "clustering" else None,
        )

    _spawn(run_id, paths, go)
    return run_id


def _spawn(run_id: str, paths: RunPaths, go) -> None:
    """Run ``go()`` (run_agents / resume_agents) in a background thread and keep ``status.json`` current."""

    def work() -> None:
        job = _JOBS[run_id]
        try:
            res = go()
            if res.paused:
                _write_status(paths, state="awaiting_review", paused_at=datetime.now(UTC).isoformat())
            else:
                _write_status(paths, state="finished", finished_at=datetime.now(UTC).isoformat())
        except Exception as exc:  # noqa: BLE001 - a crash is a result to show, not a dead thread
            logger.exception("run %s crashed", run_id)
            job.error = f"{type(exc).__name__}: {exc}"[:500]
            _write_status(paths, state="failed", error=job.error, finished_at=datetime.now(UTC).isoformat())
        finally:
            job.finished = True

    thread = threading.Thread(target=work, name=f"run-{run_id}", daemon=True)
    with _JOBS_LOCK:
        _JOBS[run_id] = _Job(run_id=run_id, thread=thread)
    thread.start()


# ======================================================================================================
# what-if child runs and the chat (Phase 9)
# ======================================================================================================
@dataclass(frozen=True)
class _Done:
    paused: bool = False


def start_what_if(parent_run_id: str, change: dict[str, Any] | WhatIfChange) -> str:
    """Re-run a finished run's modeling (or clustering) steps with a change, as a new child run in the
    background. The parent is only read. No LLM is involved."""
    if parent_run_id.startswith("eval:"):
        raise ServiceError("what-if runs can only be made from your own runs, not from eval runs")
    try:
        parsed = change if isinstance(change, WhatIfChange) else WhatIfChange.model_validate(change)
    except ValueError as exc:
        raise ServiceError(f"bad change: {exc}") from exc
    paths = _paths(parent_run_id)
    parent = _read_state(paths)
    if parent is None or get_status(parent_run_id, tool_limit=0).state != "finished":
        raise ServiceError("a what-if needs a finished run")
    if problems := what_if_problems(parent, parsed):
        raise ServiceError("; ".join(problems))
    if busy := active_run():
        raise ServiceError(f"run {busy} is still in progress; wait for it to finish")
    root = runs_root()
    run_id = new_run_id()
    child = RunPaths.for_run(run_id, root).ensure()
    status = _read_json(paths.dir / STATUS_FILE) or {}
    _write_status(
        child,
        state="running",
        run_id=run_id,
        started_at=datetime.now(UTC).isoformat(),
        profile=status.get("profile", ""),
        goal=f"{parent.goal.text} (what-if: {parsed.describe()})",
        data=status.get("data") or parent.dataset.filename,
        target=parent.dataset.target,
        parent_run_id=parent.run_id,
    )

    def go() -> _Done:
        run_what_if(parent.run_id, parsed, runs_root=root, run_id=run_id)
        return _Done()

    _spawn(run_id, child, go)
    return run_id


_CHAT_LOCKS: dict[str, threading.Lock] = {}


@dataclass
class _ChatBackend:
    """What the chat tools may start (``tools.chat.ChatBackend``)."""

    profile: str
    data_path: Path | None
    time_column: str | None
    review_decisions: bool
    run_kwargs: dict[str, Any]

    def start_run(self, *, goal: str, target: str | None, task: str, metric: str | None) -> str:
        if self.data_path is None:
            raise ServiceError("attach a data file first")
        return start_run(
            self.data_path,
            goal,
            target=target,
            profile=self.profile,
            task=task,
            metric=metric,
            time_column=self.time_column if task == "prediction" else None,
            review_decisions=self.review_decisions,
            **{"enable_cache": False, **self.run_kwargs},
        )

    def start_what_if(self, parent_run_id: str, change: WhatIfChange) -> str:
        return start_what_if(parent_run_id, change)


def _session_dir(session: str) -> Path:
    if not session or session != Path(session).name or not session.startswith("sess-"):
        raise ServiceError("unknown chat session")
    return runs_root() / CHAT_DIR / session


def _chat_disabled(profile: str | None, state: RunState | None) -> str | None:
    cfg = load_llm_config()
    if state is not None and state.mode == "autopilot":
        return chat_agent.DISABLED_REASON
    if profile and profile in cfg.profiles and cfg.profiles[profile].is_offline_recipe:
        return chat_agent.DISABLED_REASON
    return None


def chat_view(
    *, run_id: str | None = None, session: str | None = None, profile: str | None = None
) -> dict[str, Any]:
    """The conversation of a run (or of a not-yet-started session) and whether the chat is available."""
    state = None
    reason = None
    messages: list[dict[str, Any]] = []
    if run_id:
        paths = _paths(run_id)
        state = _read_state(paths)
        if run_id.startswith("eval:"):
            reason = "Chat is available for your own runs, not for evaluation runs."
        home: Path | None = paths.dir
        profile = profile or (_read_json(paths.dir / STATUS_FILE) or {}).get("profile")
    else:
        home = _session_dir(session) if session else None
    if home is not None:
        messages = [m.model_dump() for m in chat_agent.history(home)]
    reason = reason or _chat_disabled(profile, state)
    return {
        "enabled": reason is None,
        "reason": reason,
        "run_id": run_id,
        "session": session,
        "messages": messages,
    }


def send_chat(
    message: str,
    *,
    profile: str | None = None,
    run_id: str | None = None,
    session: str | None = None,
    data_path: str | Path | None = None,
    time_column: str | None = None,
    review_decisions: bool = False,
    llm: LLMAdapter | None = None,
    run_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One chat message -> one grounded reply (blocking; a few seconds). Give ``run_id`` to talk about a run,
    or ``data_path`` (first message) / ``session`` (follow-ups) before there is one. When the reply starts a
    run from a session, the conversation moves into that run's folder. ``llm`` / ``run_kwargs`` are
    for tests."""
    text = (message or "").strip()
    if not text:
        raise ServiceError("type a message first")
    if len(text) > 1000:
        raise ServiceError("that message is too long (1000 characters at most)")
    _load_env()
    root = runs_root()
    info: dict[str, Any] = {}
    state = None
    if run_id:
        if run_id.startswith("eval:"):
            raise ServiceError("chat is available for your own runs, not for evaluation runs")
        paths = _paths(run_id)
        state = _read_state(paths)
        if state is None:
            raise ServiceError("this run has not saved anything yet; try again in a moment")
        home = paths.dir
        status = _read_json(paths.dir / STATUS_FILE) or {}
        profile = profile or status.get("profile")
    else:
        if session is None:
            session = f"sess-{uuid.uuid4().hex[:12]}"
        home = _session_dir(session)
        info = _read_json(home / "session.json") or {}
        if data_path is not None:
            info |= {"data_path": str(data_path), "time_column": time_column}
        profile = profile or info.get("profile")
    cfg = load_llm_config()
    profile = profile or cfg.active_profile
    if profile not in cfg.profiles:
        raise ServiceError(f"unknown profile {profile!r}; known: {sorted(cfg.profiles)}")
    if reason := _chat_disabled(profile, state):
        raise ServiceError(reason)
    if not run_id:
        home.mkdir(parents=True, exist_ok=True)
        (home / "session.json").write_text(json.dumps(info | {"profile": profile}), encoding="utf-8")

    stored = info.get("data_path")
    backend = _ChatBackend(
        profile=profile,
        data_path=Path(stored) if stored else None,
        time_column=info.get("time_column"),
        review_decisions=review_decisions,
        run_kwargs=run_kwargs or {},
    )
    lock = _CHAT_LOCKS.setdefault(str(home), threading.Lock())
    if not lock.acquire(blocking=False):
        raise ServiceError("a reply is still in progress")
    try:
        answer = chat_agent.chat_turn(
            home,
            text,
            llm=llm or make_llm(profile, run_id=run_id or session, enable_cache=False),
            runs_root=root,
            run_id=state.run_id if state else None,
            data_path=Path(stored) if stored and not run_id else None,
            backend=backend,
        )
    except chat_agent.ChatDisabled as exc:
        raise ServiceError(str(exc)) from exc
    finally:
        lock.release()
    started = next((a for a in answer.actions if a["type"] == "run_started"), None)
    if started and not run_id:
        chat_agent.move_conversation(home, RunPaths.for_run(started["run_id"], root).dir)
    return {
        "session": session,
        "run_id": run_id,
        "started_run": started["run_id"] if started else None,
        "message": answer.model_dump(),
    }


# ======================================================================================================
# human review of the decisions (Phase 6)
# ======================================================================================================
def get_review(run_id: str) -> dict[str, Any]:
    """What a paused run asks the reviewer: every proposed decision, its kind, rationale (references
    resolved) and whether overriding it needs a reason. Read from the persisted state, so it survives a
    restart. ``pending`` is False once the review was answered."""
    from dsagent.core.review import review_payload

    paths = _paths(run_id)
    state = _read_state(paths)
    if state is None:
        raise ServiceError(f"run {run_id!r} has no readable state yet")
    status = _read_json(paths.dir / STATUS_FILE) or {}
    hr = state.human_review
    out = review_payload(state, RefResolver(paths, state).resolve)
    out["pending"] = status.get("state") == "awaiting_review"
    out["review_decisions"] = state.review_decisions
    out["answered"] = (
        {
            "at": hr.resolved_at.isoformat() if hr.resolved_at else None,
            "actions": [a.model_dump() for a in hr.actions],
        }
        if hr is not None and hr.status == "approved"
        else None
    )
    return out


def submit_review(run_id: str, actions: list[dict[str, Any]], *, llm: LLMAdapter | None = None) -> None:
    """Validate the reviewer's answers and resume the paused run in the background. Raises
    ``core.review.ReviewError`` (with every problem listed) without resuming when an answer is unacceptable,
    e.g. a policy exclusion overridden without a typed reason. ``llm`` is for tests."""
    from dsagent.agents.graph import resume_agents
    from dsagent.core.review import ReviewError, validate_actions
    from dsagent.core.state import ReviewAction

    paths = _paths(run_id)
    status = _read_json(paths.dir / STATUS_FILE) or {}
    if status.get("state") != "awaiting_review":
        raise ServiceError(f"run {run_id} is not waiting for a review")
    if busy := active_run():
        raise ServiceError(f"run {busy} is still in progress; wait for it to finish")
    state = _read_state(paths)
    if state is None:
        raise ServiceError(f"run {run_id!r} has no readable state")
    try:
        parsed = [ReviewAction.model_validate(a) for a in actions]
    except ValueError as exc:
        raise ReviewError([f"bad answer: {exc}"]) from exc
    problems = validate_actions(state, parsed)
    if problems:
        raise ReviewError(problems)
    _load_env()
    root, rid = _locate(run_id)
    _write_status(paths, state="running", resumed_at=datetime.now(UTC).isoformat())
    answer = {"actions": [a.model_dump() for a in parsed]}
    profile = status.get("profile") or None
    cache = None if status.get("llm_cache") is None else bool(status.get("llm_cache"))
    _spawn(
        rid,
        paths,
        lambda: resume_agents(rid, answer, runs_root=root, profile=profile, llm=llm, enable_cache=cache),
    )


def wait(run_id: str, timeout: float | None = None) -> bool:
    """Block until the run's thread ends (tests, scripts). Returns True when it has finished."""
    with _JOBS_LOCK:
        job = _JOBS.get(run_id)
    if job is None:
        return True
    job.thread.join(timeout)
    return not job.thread.is_alive()


# ======================================================================================================
# live status
# ======================================================================================================
class StageStatus(_M):
    id: str
    label: str
    status: str  # pending | running | done | failed | skipped
    seconds: float = 0.0
    runs: int = 0  # how many times the stage ran (a Critic reopen repeats stages)


class ToolEvent(_M):
    seq: int
    at: str
    agent: str
    agent_label: str
    tool: str
    ok: bool
    seconds: float
    error: str | None = None


class RunStatus(_M):
    run_id: str
    state: str  # running | finished | stopped | failed | interrupted
    done: bool
    goal: str = ""
    data: str = ""
    profile: str = ""
    current_stage: str | None = None
    current_label: str | None = None
    stages: list[StageStatus]
    tools: list[ToolEvent]  # newest last
    n_tools: int = 0
    n_tool_errors: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    requests: int = 0
    elapsed_s: float = 0.0
    stop_reason: str | None = None
    llm_cache: bool | None = None  # None: not recorded (older runs, eval runs)
    error: str | None = None
    signed_off: bool = False
    notes: list[str] = Field(default_factory=list)  # policy exclusions, fallbacks, warnings so far
    recoveries: list[dict[str, Any]] = Field(default_factory=list)  # what the orchestrator handled


def _read_json(path: Path) -> dict[str, Any] | None:
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (PermissionError, ValueError):  # being replaced right now
            time.sleep(0.05)
    return None


def _read_state(paths: RunPaths) -> RunState | None:
    doc = _read_json(paths.state_json)
    if doc is None:
        return None
    try:
        return RunState.model_validate(doc)
    except ValueError:
        return None


def _read_trace(paths: RunPaths) -> list[dict[str, Any]]:
    try:
        return read_trace(paths.trace_jsonl)
    except FileNotFoundError:
        return []
    except ValueError:  # a half-written last line
        out = []
        for line in paths.trace_jsonl.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                break
        return out


def _stage_statuses(trace: list[dict[str, Any]], state: RunState | None, finished: bool) -> list[StageStatus]:
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    secs: dict[str, float] = {}
    for e in trace:
        sid = STAGE_OF_NODE.get(e.get("node", ""))
        if sid is None:
            continue
        if e["type"] == "node_start":
            starts[sid] = starts.get(sid, 0) + 1
        elif e["type"] == "node":
            ends[sid] = ends.get(sid, 0) + 1
            secs[sid] = secs.get(sid, 0.0) + float(e.get("seconds", 0.0))
    has_starts = any(e["type"] == "node_start" for e in trace)
    failed_kinds = (
        {s.kind.value for s in state.plan.steps if s.status == "failed"} if state and state.plan else set()
    )
    out = []
    for sid, label, _, kinds in STAGES:
        n_end = ends.get(sid, 0)
        n_start = starts.get(sid, n_end) if has_starts else n_end
        if n_start > n_end and not finished:
            status = "running"
        elif n_end > 0:
            status = "done"
        else:
            status = "skipped" if finished else "pending"
        if status in ("done", "running") and set(kinds) & failed_kinds:
            status = "failed"
        if sid == "plan" and finished and n_end == 0 and not (state and state.parent_run_id):
            status = "failed"
        out.append(
            StageStatus(id=sid, label=label, status=status, seconds=round(secs.get(sid, 0.0), 1), runs=n_end)
        )
    return out


def _tool_events(state: RunState | None, limit: int) -> list[ToolEvent]:
    if state is None:
        return []
    out = []
    for i, r in enumerate(state.tool_calls):
        out.append(
            ToolEvent(
                seq=i + 1,
                at=r.started_at.isoformat(timespec="seconds"),
                agent=r.agent or "",
                agent_label=AGENT_LABELS.get(r.agent or "", r.agent or ""),
                tool=r.tool,
                ok=r.ok,
                seconds=round(r.seconds, 2),
                error=r.error,
            )
        )
    return out[-limit:]


def _usage_from_trace(trace: list[dict[str, Any]]) -> tuple[int, int, float, int]:
    t_in = t_out = req = 0
    cost = 0.0
    for e in trace:
        if e["type"] == "llm" and e.get("ok", True):
            t_in += int(e.get("tokens_in", e.get("prompt_tokens", 0)) or 0)
            t_out += int(e.get("tokens_out", e.get("completion_tokens", 0)) or 0)
            cost += float(e.get("cost_usd", 0.0) or 0.0)
            req += 1
    return t_in, t_out, cost, req


def _parse_ts(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def get_status(run_id: str, *, tool_limit: int = 60) -> RunStatus:
    """Where the run is: stage timeline, tool-call feed, tokens / cost so far. Cheap enough to poll every
    second or two. Works for running, finished and old runs alike."""
    paths = _paths(run_id)
    status = _read_json(paths.dir / STATUS_FILE) or {}
    state = _read_state(paths)
    trace = _read_trace(paths)
    with _JOBS_LOCK:
        job = _JOBS.get(_locate(run_id)[1])
    alive = job is not None and job.thread.is_alive()
    raw_state = status.get("state")
    if alive:
        st = "running"
    elif raw_state == "failed" or (job is not None and job.error):
        st = "failed"
    elif raw_state == "awaiting_review":
        st = "awaiting_review"  # paused for a person; the checkpoint on disk survives restarts
    elif raw_state == "running":
        st = "interrupted"  # the process that was running it is gone
    elif state is not None and state.stop_reason and state.stop_reason not in DONE_REASONS:
        st = "stopped"
    else:
        st = "finished"
    done = st != "running"
    stages = _stage_statuses(trace, state, finished=st not in ("running", "awaiting_review"))
    running = next((s for s in stages if s.status == "running"), None)
    t_in, t_out, cost, req = _usage_from_trace(trace)
    if state is not None and state.llm_usage and done:
        u = state.llm_usage
        t_in, t_out = int(u.get("prompt_tokens", t_in)), int(u.get("completion_tokens", t_out))
        cost, req = float(u.get("cost_usd", cost)), int(u.get("requests", req))
    start_ts = _parse_ts(status.get("started_at")) or (state.created_at.timestamp() if state else None)
    end_ts = _parse_ts(status.get("finished_at")) if done else None
    if end_ts is None and done and trace:
        end_ts = _parse_ts(trace[-1].get("ts"))
    now = end_ts if done and end_ts else time.time()
    notes: list[str] = []
    if state is not None:
        for d in state.decisions:
            if d.agent == "policy":
                notes.append(f"Policy excluded {d.column}")
        notes += [f"{w.code}: {w.message}" for w in state.warnings if w.code != "LLM_FALLBACK"][-4:]
    tools = _tool_events(state, tool_limit)
    return RunStatus(
        run_id=run_id,
        state=st,
        done=done,
        goal=status.get("goal") or (state.goal.text if state else ""),
        data=status.get("data") or (state.dataset.filename if state else ""),
        profile=status.get("profile", ""),
        current_stage=running.id if running else None,
        current_label=running.label if running else None,
        stages=stages,
        tools=tools,
        n_tools=len(state.tool_calls) if state else 0,
        n_tool_errors=sum(1 for r in state.tool_calls if not r.ok) if state else 0,
        tokens_in=t_in,
        tokens_out=t_out,
        cost_usd=round(cost, 5),
        requests=req,
        elapsed_s=round(max(0.0, now - start_ts), 1) if start_ts else 0.0,
        stop_reason=state.stop_reason if state else None,
        llm_cache=status.get("llm_cache"),
        error=(job.error if job and job.error else status.get("error")),
        signed_off=bool(state.critic_signoff) if state else False,
        notes=notes,
        recoveries=[r.model_dump(mode="json") for r in state.recoveries] if state else [],
    )


# ======================================================================================================
# results
# ======================================================================================================
class EvidenceView(_M):
    output_id: str
    field: str
    tool: str
    value: str | None = None


class FindingView(_M):
    id: str
    agent: str
    agent_label: str
    category: str
    severity: str
    title: str
    detail: str
    columns: list[str]
    evidence: list[EvidenceView]


class DecisionView(_M):
    id: str
    by: str  # policy | principal
    kind: str  # policy | principal | override
    action: str
    column: str | None
    status: str
    rationale: str
    evidence: list[EvidenceView]


class Check(_M):
    id: str
    title: str
    passed: bool
    critical: bool
    detail: str


class Checklist(_M):
    name: str
    label: str
    passed: bool
    summary: str
    checks: list[Check]


class FeatureCandidate(_M):
    spec_id: str
    description: str
    n_features: int | None
    cv_mean: float | None
    cv_std: float | None
    baseline_mean: float | None
    gain: float | None
    se: float | None
    kept: bool
    verdict: str
    steps: list[str]


class LocalExplanation(_M):
    row_index: int
    sentence: str
    predicted: str
    actual: str
    contributions: list[dict[str, Any]]


class RunResults(_M):
    run_id: str
    status: str
    goal: str
    dataset: dict[str, Any]
    headline: dict[str, Any]
    executive_summary: str | None
    limitations: str | None
    next_steps: list[str]
    findings: list[FindingView]
    decisions: list[DecisionView]
    excluded_columns: list[str]
    policy_excluded: list[str]
    overridden: list[str]
    warnings: list[dict[str, str]]
    features: dict[str, Any]
    models: dict[str, Any]
    tuning: dict[str, Any]
    explain: dict[str, Any]
    critic: dict[str, Any]
    report: dict[str, Any]
    logs: dict[str, Any]
    clustering: dict[str, Any] | None = None  # set for a clustering run
    whatif: dict[str, Any] | None = None  # set for a what-if child run
    what_ifs: list[dict[str, str]] = Field(default_factory=list)  # the children of this run


class _Outputs:
    """Saved tool outputs of one run, addressed by tool name (current pass for the modeling tools)."""

    def __init__(self, paths: RunPaths, state: RunState) -> None:
        self.paths, self.state = paths, state
        self._cache: dict[str, dict[str, Any]] = {}

    def doc(self, output_id: str) -> dict[str, Any] | None:
        if output_id not in self._cache:
            try:
                self._cache[output_id] = load_output(self.paths, output_id)
            except (FileNotFoundError, ValueError):
                return None
        return self._cache[output_id]

    def all(self, tool: str, *, agent: str | None = None, current_pass: bool = False):
        """``[(output_id, input, output)]`` of successful calls of ``tool``, oldest first."""
        start = self.state.pass_start() if current_pass else 0
        out = []
        for r in self.state.tool_calls[start:]:
            if r.tool != tool or not r.ok or (agent and r.agent != agent):
                continue
            d = self.doc(r.output_id)
            if d is not None:
                out.append((r.output_id, d.get("input") or {}, d.get("output") or {}))
        return out

    def last(
        self, tool: str, *, agent: str | None = None
    ) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
        got = self.all(tool, agent=agent)
        return got[-1] if got else None


def _family_display(task_type: str | None):
    """Show a resolved model-family value (a ref ending in ``family``) by its display name."""

    def display(ref, value: str) -> str:
        if ref.field.split(".")[-1].endswith("family") and value in ("linear", "random_forest", "dummy"):
            label = family_label(value, task_type)
            return label[0].lower() + label[1:] if value != "dummy" else label.lower()
        return value

    return display


def _resolve(resolver: RefResolver, text: str | None) -> str:
    if not text:
        return ""
    try:
        state = getattr(resolver, "state", None)
        return resolver.resolve(text, display=_family_display(state.dataset.task_type if state else None))
    except RefError:
        import re

        return re.sub(r"\{\{[^}]*\}\}", "…", text)  # an unresolvable placeholder shows as an ellipsis


def _tool_of(output_id: str) -> str:
    return output_id.rsplit("-", 1)[0]


def _evidence_views(resolver: RefResolver, refs) -> list[EvidenceView]:
    out = []
    for e in refs:
        val: str | None
        try:
            v = resolver.value(e, scalar=False)
            val = json.dumps(v, default=str)[:300] if not isinstance(v, str) else v[:300]
        except RefError:
            val = None
        out.append(EvidenceView(output_id=e.output_id, field=e.field, tool=_tool_of(e.output_id), value=val))
    return out


def _fig(out: dict[str, Any] | None, key: str = "figure") -> dict[str, Any] | None:
    return out.get(key) if out else None


def _describe_step(step: dict[str, Any]) -> str:
    op = step.get("op", "?")
    if op == "ratio":
        return f"ratio: {step.get('numerator')} / {step.get('denominator')}"
    if op == "interaction":
        return "interaction: " + " x ".join(
            step.get("columns", []) or [step.get("a", "?"), step.get("b", "?")]
        )
    cols = step.get("columns")
    extra = f" ({', '.join(map(str, cols))})" if cols else ""
    return f"{op}{extra}"


def _local_sentence(ex: dict[str, Any], class_label: str | None) -> str:
    """Plain-language reading of one shap_local row. Only formats numbers the tool produced."""
    pred = ex.get("predicted_class")
    actual = ex.get("actual_class")
    top = ex.get("top_contributions") or []
    if pred is None:  # regression
        pv, av = ex.get("predicted_value"), ex.get("actual_value")
        head = f"The model predicted {pv:.4g}; the actual value was {av:.4g}."
    else:
        p = ex.get("predicted_probability")
        head = (
            f"Predicted '{pred}'"
            + (f" with probability {p:.0%}" if p is not None else "")
            + f"; actual: '{actual}'."
        )
    ups = [c for c in top if c["shap"] > 0][:2]
    downs = [c for c in top if c["shap"] < 0][:2]
    target = f" the '{class_label}' outcome" if class_label else " the prediction"
    parts = []
    if ups:
        parts.append(
            "pushing toward" + target + ": " + ", ".join(f"{c['feature']} ({c['shap']:+.2f})" for c in ups)
        )
    if downs:
        parts.append("pushing away: " + ", ".join(f"{c['feature']} ({c['shap']:+.2f})" for c in downs))
    return head + (" Main drivers: " + "; ".join(parts) + "." if parts else "")


def _checklist(name: str, label: str, o: dict[str, Any]) -> Checklist:
    return Checklist(
        name=name,
        label=label,
        passed=bool(o.get("passed")),
        summary=o.get("summary", ""),
        checks=[
            Check(**{k: c[k] for k in ("id", "title", "passed", "critical", "detail")})
            for c in o.get("checks", [])
        ],
    )


def _selected_family(outs: _Outputs) -> str | None:
    lb = outs.last("leaderboard")
    return lb[2].get("selected_family") if lb else None


def load_results(run_id: str) -> RunResults:
    """Everything the results tabs need, from the persisted run. Safe on unfinished or stopped runs: sections
    that do not exist yet are empty."""
    paths = _paths(run_id)
    state = _read_state(paths)
    if state is None:
        raise ServiceError(f"run {run_id!r} has no readable state yet")
    st = get_status(run_id, tool_limit=0)
    outs = _Outputs(paths, state)
    resolver = RefResolver(paths, state)
    d = state.dataset

    # ---- headline ----
    fe = outs.last("final_holdout_evaluation")
    lb = outs.last("leaderboard")
    fo = fe[2] if fe else {}
    lbo = lb[2] if lb else {}
    gap = outs.last("overfit_gap")
    headline: dict[str, Any] = {
        "selected_model": fo.get("family") or lbo.get("selected_family"),
        "metric": fo.get("metric") or lbo.get("metric"),
        "higher_is_better": fo.get("higher_is_better", lbo.get("higher_is_better")),
        "cv_mean": fo.get("cv_mean", lbo.get("selected_mean")),
        "cv_std": fo.get("cv_std"),
        "test_score": fo.get("test_score"),
        "test_delta": fo.get("delta"),
        "within_cv_noise": fo.get("within_cv_noise"),
        "baseline": lbo.get("dummy_mean"),
        "margin_over_baseline": lbo.get("best_margin_over_dummy"),
        "overfit_severity": gap[2].get("severity") if gap else None,
        "n_train": fo.get("n_train", d.split.n_train if d.split else None),
        "n_test": fo.get("n_test", d.split.n_test if d.split else None),
        "critic_signoff": state.critic_signoff,
        "n_excluded": len(state.excluded_columns()),
        "final_evaluated": fe is not None,
        "cost_usd": st.cost_usd,
        "tokens": st.tokens_in + st.tokens_out,
        "elapsed_s": st.elapsed_s,
        "stop_reason": state.stop_reason,
    }

    # ---- narrative (the Principal's report text, placeholders resolved) ----
    rr = outs.last("render_report")
    summary = limitations = None
    steps: list[str] = []
    if rr is not None:
        inp = rr[1]
        summary = _resolve(resolver, inp.get("executive_summary"))
        limitations = _resolve(resolver, inp.get("limitations")) or None
        steps = [_resolve(resolver, s) for s in inp.get("next_steps") or []]

    if state.parent_run_id:  # a what-if writes no report: say what it is, without numbers
        summary = (
            f"This is a what-if of an earlier run: {state.whatif}. The models were compared "
            f"by cross-validation on "
            "the training data only; the held-out test split was not read. To see the "
            "difference, open the original "
            "run and ask its chat to compare them."
        )

    # ---- findings / decisions ----
    findings = [
        FindingView(
            id=f.id,
            agent=f.agent,
            agent_label=AGENT_LABELS.get(f.agent, f.agent),
            category=f.category,
            severity=f.severity,
            title=name_families(_resolve(resolver, f.title), state.dataset.task_type) or "",
            detail=name_families(_resolve(resolver, f.detail), state.dataset.task_type) or "",
            columns=f.columns,
            evidence=_evidence_views(resolver, f.evidence),
        )
        for f in state.findings
    ]
    overridden = set(state.overridden_columns())
    decisions = []
    for x in state.decisions:
        kind = (
            "override"
            if x.action == "override_keep"
            else {"policy": "policy", "user": "reviewer"}.get(x.agent, "principal")
        )
        decisions.append(
            DecisionView(
                id=x.id,
                by=x.agent,
                kind=kind,
                action=x.action,
                column=x.column,
                status=x.status,
                rationale=_resolve(resolver, x.rationale),
                evidence=_evidence_views(resolver, x.evidence),
            )
        )

    # ---- features ----
    final_spec_id = FeatureSpec.model_validate(state.feature_spec).spec_id if state.feature_spec else None
    cands: list[FeatureCandidate] = []
    baseline_mean = None
    for _, inp, o in outs.all("evaluate_feature_set_cv", agent="feature_engineer"):
        sc, cmp_ = o.get("scored") or {}, o.get("compared") or {}
        if cmp_:
            baseline_mean = cmp_.get("mean", baseline_mean)
        spec_steps = [
            _describe_step(s) for s in (inp.get("spec") or {}).get("steps", []) if s.get("op") != "drop"
        ]
        cands.append(
            FeatureCandidate(
                spec_id=sc.get("spec_id", "?"),
                description="; ".join(spec_steps) or "plain baseline (defaults only)",
                n_features=sc.get("n_features_out"),
                cv_mean=sc.get("mean"),
                cv_std=sc.get("std"),
                baseline_mean=cmp_.get("mean"),
                gain=o.get("gain"),
                se=o.get("se"),
                kept=sc.get("spec_id") == final_spec_id,
                verdict=o.get("verdict") or "",
                steps=spec_steps,
            )
        )
    features = {
        "metric": (outs.last("evaluate_feature_set_cv") or ("", {}, {}))[2].get("metric"),
        "baseline_mean": baseline_mean,
        "baseline_spec_id": (
            (outs.last("evaluate_feature_set_cv") or ("", {}, {}))[2].get("compared") or {}
        ).get("spec_id"),
        "final_spec_id": final_spec_id,
        "kept_baseline": not any(c.kept for c in cands if c.baseline_mean is not None),
        "candidates": [c.model_dump() for c in cands],
        "findings": [f.id for f in findings if f.agent == "feature_engineer"],
    }

    # ---- models ----
    diag = {}
    for tool_name in ("confusion_matrix_cv", "roc_curve", "residuals_cv"):
        got = outs.last(tool_name)
        if got:
            diag[tool_name] = {
                "title": got[2].get("title"),
                "summary": got[2].get("summary"),
                "figure": _fig(got[2]),
            }
    lbar = outs.last("leaderboard_bar")
    models = {
        "metric": lbo.get("metric"),
        "higher_is_better": lbo.get("higher_is_better"),
        "selected_family": lbo.get("selected_family"),
        "selection_reason": lbo.get("selection_reason"),
        "summary": lbo.get("summary"),
        "rows": lbo.get("rows", []),
        "bar_figure": _fig(lbar[2]) if lbar else None,
        "diagnostics": diag,
        "overfit": (gap[2] if gap else None),
    }

    # ---- tuning ----
    curves = []
    for oid, _, o in outs.all("validation_curve", current_pass=True):
        rec = o.get("recommendation") or {}
        curves.append(
            {
                "output_id": oid,
                "family": o.get("family"),
                "param": o.get("param"),
                "values": o.get("values"),
                "recommended_value": rec.get("recommended_value"),
                "best_value": rec.get("best_value"),
                "reason": rec.get("reason"),
                "overfit": (o.get("overfit_at_recommended") or {}).get("explanation"),
                "figure": _fig(o),
                # raw series for a custom-drawn curve (the recommended point is marked on it)
                "metric": o.get("metric"),
                "higher_is_better": o.get("higher_is_better"),
                "cv_mean": o.get("cv_mean"),
                "cv_se": o.get("cv_se"),
                "train_mean": o.get("train_mean"),
                "recommended_score": rec.get("recommended_score"),
                "best_score": rec.get("best_score"),
                "chose_simpler": rec.get("chose_simpler"),
                "best_is_grid_edge": rec.get("best_is_grid_edge"),
                "threshold": rec.get("threshold"),
            }
        )
    lc = outs.last("learning_curve")
    op = outs.last("optuna_search")
    opp = outs.last("optuna_plots")
    tuning = {
        "curves": curves,
        "learning_curve": (
            {
                "family": lc[2].get("family"),
                "verdict": lc[2].get("verdict"),
                "still_improving": lc[2].get("still_improving"),
                "figure": _fig(lc[2]),
            }
            if lc
            else None
        ),
        "optuna": (
            {
                "summary": op[2].get("summary"),
                "note": op[2].get("note"),
                "family": op[2].get("family"),
                "best_params": op[2].get("best_params"),
                "best_cv_mean": op[2].get("best_cv_mean"),
                "first_trial_cv_mean": op[2].get("first_trial_cv_mean"),
                "metric": op[2].get("metric"),
                "n_complete": op[2].get("n_complete"),
                "n_pruned": op[2].get("n_pruned"),
                "trials": op[2].get("trials", []),
                "history_figure": _fig(opp[2], "history_figure") if opp else None,
                "importance_figure": _fig(opp[2], "importance_figure") if opp else None,
                "importances": (opp[2].get("importances") if opp else None) or [],
            }
            if op
            else None
        ),
        "findings": [f.id for f in findings if f.category == "tuning"],
    }

    # ---- explain ----
    sg = outs.last("shap_global")
    sl = outs.last("shap_local")
    sb = outs.last("shap_bar")
    sw = outs.last("shap_beeswarm")
    local = []
    if sl:
        for ex in sl[2].get("explanations", []):
            local.append(
                LocalExplanation(
                    row_index=ex["row_index"],
                    sentence=_local_sentence(ex, sl[2].get("class_label")),
                    predicted=str(ex.get("predicted_class", ex.get("predicted_value"))),
                    actual=str(ex.get("actual_class", ex.get("actual_value"))),
                    contributions=ex.get("top_contributions", []),
                ).model_dump()
            )
    # when SHAP could not run, the explain step falls back to permutation importance
    pi = None if sg else outs.last("permutation_importance")
    if pi:
        sg = (
            pi[0],
            pi[1],
            {
                **pi[2],
                "features": [
                    {**f, "mean_abs_shap": f["importance"], "direction": None} for f in pi[2]["features"]
                ],
            },
        )  # fmt: skip
    explain = {
        "method": "permutation" if pi else "shap",
        "summary": sg[2].get("summary") if sg else None,
        "family": sg[2].get("family") if sg else None,
        "top_feature": sg[2].get("top_feature") if sg else None,
        "top3_share": sg[2].get("top3_share") if sg else None,
        "features": sg[2].get("features", []) if sg else [],
        "bar_figure": _fig(sb[2]) if sb else None,
        "beeswarm_figure": _fig(sw[2]) if sw else None,
        "local": local,
        "class_label": sl[2].get("class_label") if sl else None,
    }

    # ---- critic ----
    lists: list[Checklist] = []
    leak_runs = [o for _, _, o in outs.all("leakage_checklist")]
    is_after = lambda o: any(c["id"] == "test_split_read_once" for c in o.get("checks", []))  # noqa: E731
    before = [o for o in leak_runs if not is_after(o)]
    after = [o for o in leak_runs if is_after(o)]
    for tool_name, label in (
        ("verify_numbers", "Number verification"),
        ("cluster_checklist", "Clustering"),
        ("leakage_checklist", "Leakage"),
        ("methodology_checklist", "Methodology"),
    ):
        got = (
            before
            if tool_name == "leakage_checklist"
            else [o for _, _, o in outs.all(tool_name, agent="critic")]
        )
        if got:
            lists.append(_checklist(tool_name, label, got[-1]))
    if after:
        lists.append(_checklist("leakage_after_final", "Leakage (after final evaluation)", after[-1]))
    critic = {
        "signoff": state.critic_signoff,
        "checklists": [c.model_dump() for c in lists],
        "reopens": [{"step": r.kind.value, "reason": _resolve(resolver, r.reason)} for r in state.reopens],
        "findings": [f.id for f in findings if f.agent == "critic"],
        "blocked": bool(state.stop_reason and "Critic blocked" in state.stop_reason),
    }

    # ---- report / downloads, logs ----
    files = {
        "report.md": paths.dir / "report.md",
        "report.html": paths.dir / "report.html",
        "state.json": paths.state_json,
        "model_validation.md": paths.dir / "model_validation.md",
        "model_validation.html": paths.dir / "model_validation.html",
    }
    report = {name: p.exists() for name, p in files.items()}
    usage = state.llm_usage or {}
    trace = _read_trace(paths)
    logs = {
        "tool_calls": [
            {
                "n": i + 1,
                "agent": AGENT_LABELS.get(r.agent or "", r.agent or ""),
                "tool": r.tool,
                "ok": r.ok,
                "seconds": round(r.seconds, 2),
                "error": r.error,
            }
            for i, r in enumerate(state.tool_calls)
        ],
        "per_agent": [
            {
                "agent": AGENT_LABELS.get(role, role),
                "requests": b.get("requests", 0),
                "tokens": b.get("tokens", 0),
                "cost_usd": round(float(b.get("cost_usd", 0.0)), 5),
            }
            for role, b in (usage.get("by_role") or {}).items()
        ],
        "by_profile": usage.get("by_profile") or {},
        "totals": {
            "requests": usage.get("requests"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": usage.get("cost_usd"),
            "cache_hits": usage.get("cache_hits"),
            "retries": usage.get("retries"),
            "fallbacks": usage.get("fallbacks"),
        },
        "events": [
            {
                k: v
                for k, v in e.items()
                if k
                in (
                    "seq",
                    "ts",
                    "type",
                    "agent",
                    "step",
                    "node",
                    "tool",
                    "ok",
                    "seconds",
                    "event",
                    "error",
                    "stop_reason",
                    "model",
                    "tokens_in",
                    "tokens_out",
                    "cost_usd",
                    "columns",
                )
            }
            for e in trace
            if e["type"] != "llm_event" or e.get("event") != "rate_limit_wait"
        ],
    }
    return RunResults(
        run_id=run_id,
        status=st.state,
        goal=state.goal.text,
        dataset={
            "filename": d.filename,
            "rows": d.n_rows_used,
            "rows_original": d.n_rows_original,
            "cols": d.n_cols,
            "sampled": d.sampled,
            "target": d.target,
            "task_type": d.task_type,
            "time_column": d.time_column,
            "n_train": d.split.n_train if d.split else None,
            "n_test": d.split.n_test if d.split else None,
        },
        headline=headline,
        executive_summary=summary,
        limitations=limitations,
        next_steps=steps,
        findings=findings,
        decisions=decisions,
        excluded_columns=state.excluded_columns(),
        policy_excluded=state.policy_excluded_columns(),
        overridden=sorted(overridden),
        warnings=[{"code": w.code, "message": w.message} for w in state.warnings if w.code != "LLM_FALLBACK"],
        features=features,
        models=models,
        tuning=tuning,
        explain=explain,
        critic=critic,
        report=report,
        logs=logs,
        clustering=_clustering_results(state, outs, resolver),
        whatif=(
            {"parent_run_id": state.parent_run_id, "change": state.whatif} if state.parent_run_id else None
        ),
        what_ifs=_children(paths, state.run_id) if not run_id.startswith("eval:") else [],
    )


def _children(paths: RunPaths, run_id: str) -> list[dict[str, str]]:
    """The what-if runs made from this run, oldest first."""
    found = []
    for d in paths.root.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        doc = _read_json(d / "state.json")
        if doc and doc.get("parent_run_id") == run_id:
            found.append((doc.get("created_at", ""), {"run_id": d.name, "change": doc.get("whatif") or ""}))
    return [x for _, x in sorted(found, key=lambda t: t[0])]


def _clustering_results(state: RunState, outs: _Outputs, resolver: RefResolver) -> dict[str, Any] | None:
    """Everything the clustering layout shows, copied from the clustering tools' saved outputs."""
    if not state.is_clustering:
        return None
    c = state.clustering

    def output(output_id: str | None) -> dict[str, Any]:
        doc = outs.doc(output_id) if output_id else None
        return (doc or {}).get("output") or {}

    rec = output(c.recommend_output_id if c else None)
    scores = output(c.choose_k_output_id if c else None)
    prep = output(c.preprocess_output_id if c else None)
    prof = output(c.profile_output_id if c else None)
    hdb = output(c.hdbscan_output_id if c else None)

    def chart(tool_name: str) -> dict[str, Any] | None:
        got = outs.last(tool_name)
        return _fig(got[2]) if got else None

    names = {s.cluster: s for s in state.segments}
    segments = []
    for p in prof.get("clusters", []):
        s = names.get(p["cluster"])
        segments.append(
            {
                "cluster": p["cluster"],
                "name": s.name if s else f"Segment {p['cluster']}",
                "description": _resolve(resolver, s.description) if s else "",
                "size": p["size"],
                "share": p["share"],
                "headline": p.get("headline", ""),
                "distinguishing": p.get("distinguishing", []),
                "numeric": p.get("numeric", []),
                "categories": p.get("categories", []),
            }
        )
    return {
        "done": c is not None,
        "meaningful": c.meaningful if c else None,
        "k": c.k if c else None,
        "algorithm": c.algorithm if c else None,
        "algorithm_name": rec.get("algorithm_name"),
        "verdict": rec.get("verdict"),
        "reason": rec.get("reason"),
        "silhouette": rec.get("silhouette"),
        "null_silhouette": rec.get("null_silhouette"),
        "stability": rec.get("stability"),
        "best_stability_any": rec.get("best_stability_any"),
        "columns_used": prep.get("input_columns") or prof.get("columns") or [],
        "preprocess_summary": prep.get("summary"),
        "n_rows": scores.get("n_rows"),
        "k_rows": scores.get("rows", []),
        "segments": segments,
        "k_figure": chart("k_selection_chart"),
        "scatter_figure": chart("cluster_scatter"),
        "heatmap_figure": chart("profile_heatmap"),
        "hdbscan_summary": hdb.get("summary"),
    }


# ======================================================================================================
# the saved model: card and scoring new data (Phase 6)
# ======================================================================================================
SCORE_PREVIEW_ROWS = 200


def model_card(run_id: str) -> dict[str, Any] | None:
    """The run's ``model_card.json`` as plain JSON, or None when no model was saved."""
    from dsagent.tools.scoring import MODEL_DIR, ScoringError, card_summary, load_card

    try:
        return card_summary(load_card(_paths(run_id).dir / MODEL_DIR))
    except ScoringError:
        return None


def score_file(run_id: str, filename: str, data: bytes) -> dict[str, Any]:
    """Score an uploaded file with the run's saved model. Stores the upload and the scored CSV under
    ``runs/<id>/scoring/`` and returns the result (rows capped at ``SCORE_PREVIEW_ROWS``) plus the scored
    file's name. Raises ``tools.scoring.ScoringError`` for schema problems (missing / wrong-type columns)."""
    from dsagent.tools.scoring import MODEL_DIR, SCORING_DIR, ScoreInput, score_new_data

    paths = _paths(run_id)
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ServiceError(f"unsupported file type {suffix!r}; use CSV, Parquet or Excel")
    folder = paths.dir / SCORING_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(filename).stem)[:60] or "data"
    src = folder / f"{stamp}_{safe}{suffix}"
    src.write_bytes(data)
    out_name = f"{stamp}_{safe}_scored.csv"
    res = score_new_data(
        ScoreInput(model_dir=str(paths.dir / MODEL_DIR), data_path=str(src), out_path=str(folder / out_name))
    )
    doc = res.model_dump()
    doc["rows"] = doc["rows"][:SCORE_PREVIEW_ROWS]
    doc["preview_rows"] = len(doc["rows"])
    doc["download"] = out_name
    doc["input_preview"] = pl.read_csv(
        folder / out_name, n_rows=SCORE_PREVIEW_ROWS, infer_schema_length=0
    ).rows(named=True)  # the uploaded columns, as text, next to the predictions
    return doc


def scored_file(run_id: str, name: str) -> Path | None:
    """Path of a scored CSV under ``runs/<id>/scoring/`` (None if absent; names with a path are refused)."""
    from dsagent.tools.scoring import SCORING_DIR

    if name != Path(name).name or not name.endswith("_scored.csv"):
        raise ServiceError("bad file name")
    p = _paths(run_id).dir / SCORING_DIR / name
    return p if p.is_file() else None


def read_run_file(run_id: str, name: str) -> bytes | None:
    """Bytes of ``report.md`` / ``report.html`` / ``state.json`` for a download button (None if absent)."""
    allowed = ("report.md", "report.html", "state.json", "trace.jsonl")
    allowed += ("model_validation.md", "model_validation.html")
    if name not in allowed:
        raise ServiceError(f"{name!r} is not a downloadable file")
    p = _paths(run_id).dir / name
    return p.read_bytes() if p.exists() else None


# ======================================================================================================
# past runs and evals
# ======================================================================================================
class RunSummary(_M):
    run_key: str  # pass this to get_status / load_results
    run_id: str
    source: str  # "runs" or "eval:<eval_id>"
    created: str  # "YYYY-mm-dd HH:MM:SS", UTC
    created_iso: str = ""  # ISO 8601 with the UTC offset, for clients that show local time
    goal: str
    dataset: str
    target: str | None
    state: str
    signed_off: bool
    has_report: bool
    cost_usd: float | None
    profile: str | None


def _summarize(root: Path, rid: str, source: str) -> RunSummary | None:
    paths = RunPaths.for_run(rid, root)
    doc = _read_json(paths.state_json)
    status = _read_json(paths.dir / STATUS_FILE) or {}
    if doc is None and not status:
        return None
    res = _read_json(paths.dir / "result.json") or {}  # present for eval runs
    key = rid if source == "runs" else f"{source}/{rid}"
    goal = (doc or {}).get("goal", {}).get("text") or status.get("goal", "")
    stop = (doc or {}).get("stop_reason")
    with _JOBS_LOCK:
        job = _JOBS.get(rid)
    if job is not None and job.thread.is_alive():
        state = "running"
    elif res.get("status") and res["status"] != "completed":
        state = res["status"]
    elif status.get("state") in ("failed", "awaiting_review"):
        state = status["state"]
    elif status.get("state") == "running":
        state = "interrupted"
    elif stop and stop not in DONE_REASONS:
        state = "stopped"
    else:
        state = "finished"
    usage = (doc or {}).get("llm_usage") or {}
    raw_created = (doc or {}).get("created_at") or status.get("started_at") or ""
    created_ts = _parse_ts(raw_created)
    return RunSummary(
        run_key=key,
        run_id=rid,
        source=source,
        created=raw_created[:19].replace("T", " "),
        created_iso=(
            datetime.fromtimestamp(created_ts, UTC).isoformat(timespec="seconds")
            if created_ts is not None
            else ""
        ),
        goal=goal,
        dataset=((doc or {}).get("dataset") or {}).get("filename") or status.get("data", ""),
        target=((doc or {}).get("dataset") or {}).get("target"),
        state=state,
        signed_off=bool((doc or {}).get("critic_signoff")),
        has_report=(paths.dir / "report.md").exists(),
        cost_usd=float(usage["cost_usd"]) if "cost_usd" in usage else res.get("cost_usd"),
        profile=status.get("profile") or res.get("profile"),
    )


def list_runs(*, include_evals: bool = True) -> list[RunSummary]:
    """Every run on disk, newest first: ``runs/`` and (optionally) ``evals/results/*/runs/``."""
    out: list[RunSummary] = []
    roots: list[tuple[Path, str]] = [(runs_root(), "runs")]
    if include_evals and evals_root().exists():
        roots += [
            (e / "runs", f"eval:{e.name}") for e in sorted(evals_root().iterdir()) if (e / "runs").is_dir()
        ]
    for root, source in roots:
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if d.is_dir() and not d.name.startswith("_"):
                s = _summarize(root, d.name, source)
                if s is not None:
                    out.append(s)
    out.sort(key=lambda r: (r.created, r.run_id), reverse=True)
    return out


class EvalSummary(_M):
    eval_id: str
    n_runs: int
    total_cost_usd: float | None
    generated: str | None
    profiles: list[str]
    has_scorecard: bool
    headline: list[str]


def list_evals() -> list[EvalSummary]:
    """Eval ids under ``evals/results`` that have a scorecard (or at least runs)."""
    out = []
    if not evals_root().exists():
        return out
    for e in sorted(evals_root().iterdir()):
        if not e.is_dir():
            continue
        sc = _read_json(e / "scorecard.json")
        n_runs = len(list((e / "runs").iterdir())) if (e / "runs").is_dir() else 0
        out.append(
            EvalSummary(
                eval_id=e.name,
                n_runs=int(sc["n_runs"]) if sc and "n_runs" in sc else n_runs,
                total_cost_usd=sc.get("total_cost_usd") if sc else None,
                generated=sc.get("generated") if sc else None,
                profiles=sorted((sc or {}).get("profiles", {}).keys()),
                has_scorecard=sc is not None,
                headline=((sc or {}).get("headline") or {}).get("lines", []),
            )
        )
    return out


def load_eval(eval_id: str) -> dict[str, Any]:
    """The full ``scorecard.json`` of an eval (headline, per-profile numbers, detection matrix, naive-baseline
    comparison, consistency, failures, per-run rows)."""
    sc = _read_json(evals_root() / eval_id / "scorecard.json")
    if sc is None:
        raise ServiceError(f"eval {eval_id!r} has no scorecard.json")
    return sc


def eval_run_keys(eval_id: str) -> list[str]:
    """Run keys of an eval's runs (to open one with ``load_results``)."""
    root = evals_root() / eval_id / "runs"
    return sorted(f"eval:{eval_id}/{d.name}" for d in root.iterdir() if d.is_dir()) if root.is_dir() else []


__all__ = [
    "RunResults",
    "RunStatus",
    "ServiceError",
    "active_run",
    "configure",
    "dataset_columns",
    "eval_run_keys",
    "get_review",
    "get_status",
    "list_benchmarks",
    "list_evals",
    "list_profiles",
    "list_runs",
    "load_eval",
    "load_results",
    "model_card",
    "read_run_file",
    "score_file",
    "scored_file",
    "results_version",
    "chart_palette",
    "chat_view",
    "save_upload",
    "send_chat",
    "start_run",
    "start_what_if",
    "submit_review",
    "wait",
]


def results_version(run_id: str) -> str:
    """A cheap token that changes when the run's persisted state changes (cache key for the UI)."""
    paths = _paths(run_id)
    parts = []
    for p in (paths.state_json, paths.dir / STATUS_FILE, paths.dir / "report.md"):
        try:
            parts.append(str(p.stat().st_mtime_ns))
        except FileNotFoundError:
            parts.append("-")
    return "|".join(parts)


def chart_palette() -> dict[str, str]:
    """The one colorblind-safe palette (Okabe-Ito) every chart tool uses, so the UI matches the charts."""
    from dsagent.tools.charts import PALETTE

    return dict(PALETTE)
