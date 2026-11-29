"""Run the Phase 4 evaluation: the full agent pipeline on the benchmark datasets, then score and write a scorecard.

    uv run python scripts/run_evals.py --profiles claude_dev --repeats 2 --datasets all --eval-id phase4
    uv run python scripts/run_evals.py --profiles claude --repeats 1 --eval-id phase4          # same eval, more runs
    uv run python scripts/run_evals.py --profiles backup --datasets leaky_churn,temporal_default,clean_housing --eval-id phase4
    uv run python scripts/run_evals.py --eval-id phase4 --score-only                           # rebuild the scorecard

RESUMABLE: runs that already have a ``result.json`` under ``evals/results/<eval-id>/runs/`` are skipped, so an
interrupted eval continues where it stopped (use ``--retry-failed`` to redo crashed / rate-limited ones).
Before running it prints the planned runs and the estimated cost and ABORTS if spent + estimate is above
``--max-usd`` (default 3.00); the limit is enforced during the eval too.

By default each profile is evaluated on its own (no fallback to another profile): a rate-limited Groq run is
recorded as a Groq result. ``--allow-fallback`` restores the normal chain.
Outputs: ``evals/results/<eval-id>/scorecard.{json,md,html}`` (open the .html in a browser).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from dsagent.evals.agent_eval import (
    DEFAULT_MAX_USD,
    DEFAULT_RESULTS_DIR,
    KNOWN_PROFILES,
    BudgetExceeded,
    load_records,
    parse_datasets,
    plan_runs,
    run_eval,
    score_eval,
)
from dsagent.evals.benchmarks import DEFAULT_DIR, load_manifest
from dsagent.evals.scorecard import build_scorecard, write_scorecard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="claude_dev", help=f"comma list of {', '.join(KNOWN_PROFILES)}")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--datasets", default="all", help="all, or a comma list of benchmark names")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    ap.add_argument("--eval-id", help="eval folder name under evals/results (default: a timestamp)")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--data-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--retry-failed", action="store_true", help="redo crashed / rate-limited runs")
    ap.add_argument(
        "--allow-fallback", action="store_true", help="let a failing profile fall back to the next"
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the estimate, run nothing")
    ap.add_argument("--score-only", action="store_true", help="do not run anything; rebuild the scorecard")
    ap.add_argument("--no-scorecard", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    load_dotenv()  # fills os.environ only; key values are never printed

    from datetime import datetime

    eval_id = args.eval_id or datetime.now().strftime("eval-%Y%m%d-%H%M")
    results, data_dir = Path(args.results_dir), Path(args.data_dir)
    manifest = load_manifest(data_dir)
    eval_dir = results / eval_id

    if not args.score_only:
        profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
        bad = [p for p in profiles if p not in KNOWN_PROFILES]
        if bad:
            ap.error(f"unknown profile(s): {bad}")
        plan = plan_runs(profiles, parse_datasets(args.datasets, manifest), args.repeats)
        try:
            run_eval(
                eval_id,
                plan,
                results_root=results,
                data_dir=data_dir,
                max_usd=args.max_usd,
                retry_failed=args.retry_failed,
                allow_fallback=args.allow_fallback,
                dry_run=args.dry_run,
            )
        except BudgetExceeded as exc:
            print(f"ABORTED (budget): {exc}")
            return 2
        if args.dry_run:
            return 0

    if args.no_scorecard or not load_records(results, eval_id):
        return 0
    print("scoring runs (incl. the naive AutoML baseline) ...")
    scores = score_eval(eval_dir, manifest)
    total = sum(r.cost_usd for r in load_records(results, eval_id))
    sc = build_scorecard(scores, manifest, eval_id, total_cost=total)
    paths = write_scorecard(eval_dir, sc)
    print("\nHEADLINE NUMBERS (" + str(sc["headline"]["profile"]) + ")")
    for ln in sc["headline"]["lines"]:
        print("  -", ln)
    print(f"\ntotal spent in this eval: ${total:.2f}")
    for k, p in paths.items():
        print(f"{k}: {p.resolve()}")
    print(f"open the scorecard:  start {paths['html'].resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
