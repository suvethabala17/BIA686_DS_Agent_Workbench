"""Run the full agent pipeline on the real-data benchmark set (Phase 6) and compare with the naive baseline.

    uv run python scripts/run_real_data.py                       # every dataset, claude_dev, no cache
    uv run python scripts/run_real_data.py adult telco_churn     # some of them
    uv run python scripts/run_real_data.py --profile autopilot   # free, no API key; -> real-autopilot/
    uv run python scripts/run_real_data.py --summary             # just print the results table

Datasets are fetched from OpenML on first use into data/real/ (gitignored). Each run is saved under
evals/results/real/runs/<run_id>/ and summarized in evals/results/real/<dataset>.json (cost, runtime, CV and
held-out score, the naive baseline on the same split, exclusions, warnings, failures). The script stops before
starting a run once the money spent in this invocation reaches --max-usd.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from dsagent.agents.graph import run_agents
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.state import RunState
from dsagent.evals.naive_baseline import naive_baseline
from dsagent.evals.real_data import REAL_DATASETS, fetch

OUT = Path("evals") / "results" / "real"


def _final(state: RunState, paths: RunPaths) -> dict | None:
    for r in reversed(state.tool_calls):
        if r.tool == "final_holdout_evaluation" and r.ok:
            return load_output(paths, r.output_id)["output"]
    return None


def run_one(name: str, profile: str, out: Path) -> dict:
    ds = REAL_DATASETS[name]
    path = fetch(name)
    t0 = time.perf_counter()
    rec: dict = {"dataset": name, "profile": profile, "target": ds.target, "task_type": ds.task_type}
    try:
        res = run_agents(
            path, ds.goal, target=ds.target, profile=profile, runs_root=out / "runs", enable_cache=False
        )
    except Exception as exc:  # noqa: BLE001 - a crash is a result
        logging.exception("run crashed")
        rec.update(
            status="crashed", error=f"{type(exc).__name__}: {exc}"[:500], seconds=time.perf_counter() - t0
        )
        return rec
    s = res.state
    paths = RunPaths.for_run(s.run_id, out / "runs")
    u = res.llm.usage
    fe = _final(s, paths)
    rec.update(
        status="completed",
        run_id=s.run_id,
        seconds=round(res.seconds, 1),
        cost_usd=round(u.cost_usd, 4),
        requests=u.requests,
        tokens=u.total_tokens,
        fallbacks=u.fallbacks,
        stop_reason=s.stop_reason,
        signed_off=s.critic_signoff,
        reopens=[r.kind.value for r in s.reopens],
        rows=s.dataset.n_rows_used,
        cols=s.dataset.n_cols,
        coercions=[f"{c.column}:{c.kind}" for c in s.dataset.coercions],
        excluded=s.excluded_columns(),
        policy_excluded=s.policy_excluded_columns(),
        warnings=[f"{w.code}: {w.message}"[:240] for w in s.warnings],
        failed_tools=[f"{r.tool}: {r.error}"[:240] for r in s.tool_calls if not r.ok],
        failed_steps=[
            f"{p.id} {p.kind.value}" for p in (s.plan.steps if s.plan else []) if p.status == "failed"
        ],
        report=(paths.dir / "report.html").exists(),
        model_saved=(paths.dir / "model" / "model_card.json").exists(),
    )
    if fe:
        rec.update(
            metric=fe["metric"], family=fe["family"], cv_mean=fe["cv_mean"], cv_std=fe["cv_std"],
            test_score=fe["test_score"], higher_is_better=fe["higher_is_better"],
        )  # fmt: skip
        try:
            nb = naive_baseline(
                paths.train_parquet, paths.test_parquet, target=ds.target, task_type=s.dataset.task_type,
                metric=fe["metric"], seed=s.limits.seed,
            )  # fmt: skip
            rec.update(naive_cv=nb.cv_mean, naive_test=nb.test_score, naive_seconds=nb.seconds)
        except Exception as exc:  # noqa: BLE001
            rec["naive_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return rec


def _f(v, nd=4) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def summary_table(out: Path = OUT) -> str:
    rows = [
        "| Dataset | Rows × cols | Metric | Model | CV (mean ± sd) | Held-out | Naive held-out | Runtime | Cost | Sign-off |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in REAL_DATASETS:
        f = out / f"{name}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("status") != "completed":
            rows.append(f"| {name} | | | | | | | | | {r.get('status')} |")
            continue
        rows.append(
            f"| {name} | {r['rows']:,} × {r['cols']} | {r.get('metric', '—')} | {r.get('family', '—')} | "
            f"{_f(r.get('cv_mean'))} ± {_f(r.get('cv_std'))} | {_f(r.get('test_score'))} | "
            f"{_f(r.get('naive_test'))} | {r['seconds'] / 60:.1f} min | ${r['cost_usd']:.3f} | "
            f"{'yes' if r['signed_off'] else 'no'} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help=f"default: all of {list(REAL_DATASETS)}")
    ap.add_argument("--profile", default="claude_dev")
    ap.add_argument("--out", type=Path, help="results folder (default: real for claude_dev, else real-<profile>)")
    ap.add_argument("--max-usd", type=float, default=1.0, help="stop starting runs once this much is spent")
    ap.add_argument("--summary", action="store_true", help="only print the results table")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    # a different profile never overwrites the claude_dev records
    out = args.out or (OUT if args.profile == "claude_dev" else OUT.with_name(f"real-{args.profile}"))
    if args.summary:
        print(summary_table(out))
        return 0
    load_dotenv()  # key values are never printed
    out.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    for name in args.datasets or list(REAL_DATASETS):
        if spent >= args.max_usd:
            print(f"budget reached (${spent:.3f} >= ${args.max_usd}); not starting {name}")
            break
        print(f"--- {name} ...", flush=True)
        rec = run_one(name, args.profile, out)
        spent += rec.get("cost_usd", 0.0) or 0.0
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        print(
            f"    {rec['status']}  {rec.get('seconds', 0):.0f}s  ${rec.get('cost_usd', 0):.4f}  "
            f"{rec.get('metric')}: CV {_f(rec.get('cv_mean'))} test {_f(rec.get('test_score'))} "
            f"naive {_f(rec.get('naive_test'))}  stop: {rec.get('stop_reason')}",
            flush=True,
        )
        for w in rec.get("failed_tools", []) + rec.get("failed_steps", []):
            print(f"    ! {w}")
    print(f"spent this invocation: ${spent:.4f}")
    print(summary_table(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
