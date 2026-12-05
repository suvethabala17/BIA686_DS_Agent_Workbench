"""Phase 4 eval harness: run the FULL agent pipeline on the benchmark datasets and score every run.

    plan_runs(...)         the runs an eval consists of (profile x dataset x repeat)
    pending_runs(...)      what is still to do (a run with a ``result.json`` is done: RESUMABLE)
    estimate_cost(...)     planned cost in USD (observed cost of earlier runs when there are some, else defaults)
    check_budget(...)      refuses to start when spent + estimate is above ``max_usd``
    run_eval(...)          executes the pending runs, saving each under ``evals/results/<eval_id>/runs/<run_id>/``
    score_eval(...)        loads every finished run and scores it (``agent_scoring``) incl. the naive baseline

Layout of one eval: ``evals/results/<eval_id>/{eval.json, runs/<run_id>/{state.json, trace.jsonl, outputs/, ...,
result.json, naive.json}, scorecard.{json,md,html}}``.

Evaluation choices (deliberate):
- every run uses ``enable_cache=False`` so tokens, time and cost are real measurements;
- by default a profile is evaluated ON ITS OWN (no fallback to another profile), so a Groq run that hits its rate
  limit is recorded as a Groq result instead of silently being served by (and billed to) Claude. Pass
  ``allow_fallback=True`` for the normal chain; retries and fallbacks are counted either way;
- the goal text is neutral (the target name only): it never contains the planted-problem description.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from dsagent.agents.graph import RunResult, run_agents
from dsagent.agents.tracing import read_trace
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.state import RunState, load_state
from dsagent.evals.agent_scoring import NaiveResult, RunEvidence, RunScore, score_run
from dsagent.evals.benchmarks import DEFAULT_DIR, BenchmarkSpec, Manifest, load_manifest
from dsagent.llm import LLMAdapter, load_llm_config

logger = logging.getLogger("dsagent.evals.agent_eval")

DEFAULT_RESULTS_DIR = Path("evals") / "results"
DEFAULT_MAX_USD = 3.00
KNOWN_PROFILES = ("autopilot", "claude_dev", "claude", "backup", "dev", "offline")
# USD per run when nothing has been measured yet. claude_dev measured ~$0.02 on leaky_churn (Haiku for everyone);
# claude puts Principal and Critic on Sonnet (several times Haiku's price). Free tiers cost nothing.
DEFAULT_COST_PER_RUN: dict[str, float] = {
    "autopilot": 0.0,
    "claude_dev": 0.03,
    "claude": 0.12,
    "backup": 0.0,
    "dev": 0.0,
    "offline": 0.0,
}
DEFAULT_SECONDS_PER_RUN: dict[str, float] = {
    "autopilot": 90.0,
    "claude_dev": 180.0,
    "claude": 240.0,
    "backup": 420.0,
    "dev": 900.0,
    "offline": 1800.0,
}
SAFETY_MARGIN = 1.25  # observed costs are inflated by this when estimating
RATE_LIMIT_MARKERS = ("ratelimit", "rate limit", "rate_limit", "429", "quota", "tokens per day", "tpd")


class BudgetExceeded(RuntimeError):
    """The planned (or actual) spend is above the ``--max-usd`` limit."""


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class RunSpec:
    profile: str
    dataset: str
    repeat: int

    @property
    def key(self) -> str:
        return f"{self.profile}__{self.dataset}__r{self.repeat}"

    @property
    def run_id(self) -> str:
        return self.key.replace("_", "-")  # one run folder per spec, stable across resumes


class RunRecord(_M):
    """``result.json``: what happened when the run was executed (scoring happens later, from the saved run)."""

    key: str
    profile: str
    dataset: str
    repeat: int
    run_id: str
    status: str  # completed | incomplete | crashed | rate_limited
    seconds: float
    cost_usd: float = 0.0
    tokens: int = 0
    stop_reason: str | None = None
    error: str | None = None
    finished_at: str = ""


# ---- planning --------------------
def parse_datasets(arg: str, manifest: Manifest) -> list[str]:
    """The prediction benchmarks. Clustering ones are scored separately (``scripts/run_cluster_evals.py``)."""
    known = [d.name for d in manifest.prediction()]
    if arg.strip().lower() == "all":
        return known
    names = [x.strip() for x in arg.split(",") if x.strip()]
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown prediction dataset(s) {unknown}; known: {known}")
    return names


def plan_runs(profiles: list[str], datasets: list[str], repeats: int) -> list[RunSpec]:
    """Profile-major order, so a budget stop leaves complete profiles rather than half of every profile."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    return [RunSpec(p, d, r) for p in profiles for d in datasets for r in range(1, repeats + 1)]


def run_dir(eval_dir: Path, spec: RunSpec) -> Path:
    return eval_dir / "runs" / spec.run_id


def result_path(eval_dir: Path, spec: RunSpec) -> Path:
    return run_dir(eval_dir, spec) / "result.json"


def is_done(eval_dir: Path, spec: RunSpec, retry_failed: bool = False) -> bool:
    """A run is done when its ``result.json`` exists. ``retry_failed`` redoes crashed / rate-limited ones."""
    p = result_path(eval_dir, spec)
    if not p.exists():
        return False
    if not retry_failed:
        return True
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("status") in ("completed", "incomplete")
    except (OSError, ValueError):
        return False


def pending_runs(eval_dir: Path, plan: list[RunSpec], retry_failed: bool = False) -> list[RunSpec]:
    return [s for s in plan if not is_done(eval_dir, s, retry_failed)]


def load_records(results_root: Path, eval_id: str | None = None) -> list[RunRecord]:
    """Finished run records of one eval (or of every eval under ``results_root``)."""
    pats = (
        [results_root / eval_id / "runs"]
        if eval_id
        else sorted(p for p in results_root.glob("*/runs") if p.is_dir())
    )
    out = []
    for runs in pats:
        for p in sorted(runs.glob("*/result.json")):
            try:
                out.append(RunRecord.model_validate_json(p.read_text(encoding="utf-8")))
            except ValueError:
                continue
    return out


def observed_cost_per_run(records: list[RunRecord]) -> dict[str, float]:
    """Mean cost of earlier runs that reached the end of the pipeline, per profile."""
    by: dict[str, list[float]] = {}
    for r in records:
        if r.status in ("completed", "incomplete") and r.cost_usd > 0:
            by.setdefault(r.profile, []).append(r.cost_usd)
    return {p: sum(v) / len(v) for p, v in by.items()}


@dataclass
class CostEstimate:
    n_runs: int
    by_profile: dict[str, tuple[int, float]]  # profile -> (runs, USD)
    usd: float
    seconds: float
    spent: float = 0.0

    def lines(self) -> list[str]:
        out = [f"planned runs: {self.n_runs}"]
        for p, (n, usd) in self.by_profile.items():
            out.append(f"  {p:<11}{n:>3} runs  ~${usd:.2f}")
        out.append(f"estimated cost: ${self.usd:.2f}   (already spent in this eval: ${self.spent:.2f})")
        out.append(f"estimated time: ~{self.seconds / 60:.0f} min")
        return out


def estimate_cost(
    pending: list[RunSpec], observed: dict[str, float] | None = None, spent: float = 0.0
) -> CostEstimate:
    """USD estimate for ``pending`` runs: an observed per-profile mean (x1.25 safety margin) when earlier runs
    exist, otherwise the built-in default per run."""
    observed = observed or {}
    by: dict[str, tuple[int, float]] = {}
    secs = 0.0
    for s in pending:
        per = (
            observed.get(s.profile, 0.0) * SAFETY_MARGIN
            if s.profile in observed
            else DEFAULT_COST_PER_RUN.get(s.profile, 0.05)
        )
        n, usd = by.get(s.profile, (0, 0.0))
        by[s.profile] = (n + 1, usd + per)
        secs += DEFAULT_SECONDS_PER_RUN.get(s.profile, 300.0)
    return CostEstimate(len(pending), by, sum(u for _, u in by.values()), secs, spent)


def check_budget(est: CostEstimate, max_usd: float) -> None:
    """Abort (BudgetExceeded) when what is already spent plus the estimate is above ``max_usd``."""
    if est.spent + est.usd > max_usd + 1e-9:
        raise BudgetExceeded(
            f"estimated ${est.usd:.2f} + already spent ${est.spent:.2f} = ${est.spent + est.usd:.2f} "
            f"is above --max-usd {max_usd:.2f}. Raise the limit or plan fewer runs."
        )


# ---- executing --------------------
def goal_for(spec: BenchmarkSpec) -> str:
    """A neutral goal. It must NOT hint at the planted problem (the manifest description does)."""
    return f"Predict {spec.target} from the other columns and tell me which columns to trust."


def make_eval_llm(profile: str, run_id: str, allow_fallback: bool) -> LLMAdapter:
    cfg = load_llm_config()
    if profile not in cfg.profiles:
        raise ValueError(f"unknown LLM profile {profile!r}; known: {sorted(cfg.profiles)}")
    cfg.active_profile = profile
    if not allow_fallback:
        cfg.fallback_order = [profile]
    return LLMAdapter(cfg, run_id=run_id, enable_cache=False)


def _looks_rate_limited(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in RATE_LIMIT_MARKERS)


def classify(state: RunState | None, trace: list[dict[str, Any]], error: str | None) -> str:
    """completed | incomplete | crashed | rate_limited."""
    if error is not None and state is None:
        return "rate_limited" if _looks_rate_limited(error) else "crashed"
    assert state is not None
    done = bool(state.dataset.split and state.dataset.split.final_eval_done) and any(
        r.tool == "render_report" and r.ok for r in state.tool_calls
    )
    if done:
        return "completed"
    blob = " ".join(
        [state.stop_reason or "", error or ""]
        + [str(e.get("error", "")) for e in trace if e.get("type") in ("llm", "turn", "llm_event")]
        + [w.message for w in state.warnings]
    )
    return "rate_limited" if _looks_rate_limited(blob) else "incomplete"


Runner = Callable[..., RunResult]


def execute_run(
    spec: RunSpec,
    eval_dir: Path,
    manifest: Manifest,
    data_dir: Path,
    *,
    allow_fallback: bool = False,
    runner: Runner = run_agents,
    llm_factory: Callable[[str, str, bool], LLMAdapter] = make_eval_llm,
) -> RunRecord:
    """One pipeline run, saved under ``runs/<run_id>/`` with a ``result.json``. Never raises for a failed run:
    a crash or a rate limit is a RESULT."""
    bench = manifest.get(spec.dataset)
    runs_root = eval_dir / "runs"
    rdir = run_dir(eval_dir, spec)
    if rdir.exists():  # a half-finished run from an interrupted eval: start it again from scratch
        shutil.rmtree(rdir)
    t0 = time.perf_counter()
    error: str | None = None
    res: RunResult | None = None
    try:
        res = runner(
            data_dir / bench.file,
            goal_for(bench),
            target=bench.target,
            time_column=bench.time_column,
            runs_root=runs_root,
            run_id=spec.run_id,
            llm=llm_factory(spec.profile, spec.run_id, allow_fallback),
        )
    except Exception as exc:  # noqa: BLE001 - recorded as the run's result
        logger.exception("run %s crashed", spec.key)
        error = f"{type(exc).__name__}: {exc}"[:400]
    seconds = time.perf_counter() - t0
    paths = RunPaths.for_run(spec.run_id, runs_root)
    state = res.state if res else (load_state(spec.run_id, runs_root) if paths.state_json.exists() else None)
    trace = read_trace(paths.trace_jsonl) if paths.trace_jsonl.exists() else []
    usage = (state.llm_usage if state else None) or {}
    status = classify(state, trace, error)
    rec = RunRecord(
        key=spec.key,
        profile=spec.profile,
        dataset=spec.dataset,
        repeat=spec.repeat,
        run_id=spec.run_id,
        status=status,
        seconds=round(seconds, 1),
        cost_usd=float(usage.get("cost_usd", 0.0)),
        tokens=int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0)),
        stop_reason=state.stop_reason if state else None,
        error=error,
        finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    paths.ensure()
    result_path(eval_dir, spec).write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return rec


def write_eval_meta(
    eval_dir: Path, eval_id: str, plan: list[RunSpec], max_usd: float, allow_fallback: bool
) -> None:
    p = eval_dir / "eval.json"
    meta = (
        json.loads(p.read_text(encoding="utf-8"))
        if p.exists()
        else {
            "eval_id": eval_id,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "invocations": [],
        }
    )
    meta["invocations"].append(
        {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "profiles": sorted({s.profile for s in plan}),
            "datasets": sorted({s.dataset for s in plan}),
            "repeats": max((s.repeat for s in plan), default=0),
            "max_usd": max_usd,
            "allow_fallback": allow_fallback,
        }
    )
    eval_dir.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_eval(
    eval_id: str,
    plan: list[RunSpec],
    *,
    results_root: Path = DEFAULT_RESULTS_DIR,
    data_dir: Path = DEFAULT_DIR,
    max_usd: float = DEFAULT_MAX_USD,
    retry_failed: bool = False,
    allow_fallback: bool = False,
    dry_run: bool = False,
    runner: Runner = run_agents,
    llm_factory: Callable[[str, str, bool], LLMAdapter] = make_eval_llm,
    echo: Callable[[str], None] = print,
) -> list[RunRecord]:
    """Print the plan and the cost estimate, abort when over budget, then run what is still pending.

    The budget is also enforced while running: after each run the actual spend is added up and the eval STOPS
    (BudgetExceeded is NOT raised; the remaining runs are simply left pending) as soon as it is above ``max_usd``."""
    manifest = load_manifest(data_dir)
    eval_dir = results_root / eval_id
    todo = pending_runs(eval_dir, plan, retry_failed)
    earlier = load_records(results_root)
    spent = sum(r.cost_usd for r in load_records(results_root, eval_id))
    est = estimate_cost(todo, observed_cost_per_run(earlier), spent)
    echo(
        f"eval {eval_id}: {len(plan)} runs in plan, {len(plan) - len(todo)} already done (resume), {len(todo)} to run"
    )
    for line in est.lines():
        echo(line)
    check_budget(est, max_usd)  # raises BudgetExceeded BEFORE anything is run
    if dry_run or not todo:
        return []
    write_eval_meta(eval_dir, eval_id, plan, max_usd, allow_fallback)
    done: list[RunRecord] = []
    for i, spec in enumerate(todo, 1):
        echo(f"[{i}/{len(todo)}] {spec.key} ...")
        rec = execute_run(
            spec,
            eval_dir,
            manifest,
            data_dir,
            allow_fallback=allow_fallback,
            runner=runner,
            llm_factory=llm_factory,
        )
        done.append(rec)
        spent += rec.cost_usd
        echo(
            f"    -> {rec.status}  {rec.seconds:.0f}s  ${rec.cost_usd:.4f}  {rec.error or rec.stop_reason or ''}"
        )
        if spent > max_usd:
            echo(
                f"BUDGET HIT: spent ${spent:.2f} > --max-usd {max_usd:.2f}. Stopping; {len(todo) - i} run(s) left pending."
            )
            break
    return done


# ---- scoring a saved eval --------------------
NEEDED_OUTPUTS = ("final_holdout_evaluation", "verify_numbers", "leakage_checklist", "methodology_checklist")


def load_evidence(eval_dir: Path, rec: RunRecord, *, compute_naive: bool = True) -> RunEvidence | None:
    runs_root = eval_dir / "runs"
    paths = RunPaths.for_run(rec.run_id, runs_root)
    if not paths.state_json.exists():
        return None
    state = load_state(rec.run_id, runs_root)
    trace = read_trace(paths.trace_jsonl) if paths.trace_jsonl.exists() else []
    outputs: dict[str, dict[str, Any]] = {}
    for r in state.tool_calls:
        if r.ok and r.tool in NEEDED_OUTPUTS:
            try:
                outputs[r.output_id] = load_output(paths, r.output_id).get("output") or {}
            except FileNotFoundError:
                continue
    ev = RunEvidence(
        state=state,
        trace=trace,
        outputs=outputs,
        report_exists=(paths.dir / "report.html").exists(),
        seconds=rec.seconds,
    )
    if compute_naive:
        ev.naive = naive_for_run(eval_dir, rec, ev)
    return ev


def naive_for_run(eval_dir: Path, rec: RunRecord, ev: RunEvidence) -> NaiveResult | None:
    """The naive baseline for a finished run (cached in ``naive.json`` next to the run)."""
    paths = RunPaths.for_run(rec.run_id, eval_dir / "runs")
    cache = paths.dir / "naive.json"
    if cache.exists():
        return NaiveResult.model_validate_json(cache.read_text(encoding="utf-8"))
    fe = ev.last("final_holdout_evaluation")
    d = ev.state.dataset
    if (
        fe is None
        or not fe.get("metric")
        or d.task_type is None
        or d.target is None
        or not paths.test_parquet.exists()
    ):
        return None
    from dsagent.evals.naive_baseline import naive_baseline  # eval-only (reads the held-out split post hoc)

    res = naive_baseline(
        paths.train_parquet,
        paths.test_parquet,
        target=d.target,
        task_type=d.task_type,
        metric=fe["metric"],
        seed=ev.state.limits.seed,
    )
    cache.write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res


def score_eval(eval_dir: Path, manifest: Manifest, *, compute_naive: bool = True) -> list[RunScore]:
    scores: list[RunScore] = []
    for rec in load_records(eval_dir.parent, eval_dir.name):
        spec = manifest.get(rec.dataset)
        ev = load_evidence(eval_dir, rec, compute_naive=compute_naive)
        if ev is None:  # crashed before the first state was written
            scores.append(
                RunScore(
                    key=rec.key,
                    profile=rec.profile,
                    dataset=rec.dataset,
                    repeat=rec.repeat,
                    status=rec.status,
                    clean_control=spec.clean_control,
                    leaky=any(p.expected_exclusion == "must" for p in spec.planted),
                    seconds=rec.seconds,
                    error=rec.error,
                    stop_reason=rec.stop_reason,
                )
            )
            continue
        scores.append(
            score_run(
                spec,
                ev,
                key=rec.key,
                profile=rec.profile,
                repeat=rec.repeat,
                status=rec.status,
                error=rec.error,
            )
        )
    return scores
