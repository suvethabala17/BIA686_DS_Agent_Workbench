"""Phase 1B demo on clean_housing (regression) and ticket_multiclass (multiclass).

    uv run python scripts/demo_phase1b.py
    uv run python scripts/demo_phase1b.py --dataset clean_housing --trials 10

For each dataset: baseline -> model comparison -> validation curves (n_estimators, max_depth) with
recommendations
-> learning curve -> Optuna (<= 15 trials) -> SHAP -> final holdout evaluation (test split read once).

Output: runs/demo/phase1b.html (self-contained; open it in a browser). Developer test report: simple styling.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from dsagent.evals.benchmarks import DEFAULT_DIR, generate_all
from dsagent.evals.demo_phase1b import collect_demo_1b, render_page

DEFAULT_DATASETS = ("clean_housing", "ticket_multiclass")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--dataset", action="append", help="benchmark name (repeatable). Default: both demo datasets"
    )
    ap.add_argument("--trials", type=int, default=15, help="Optuna trials (default 15, hard cap 30)")
    ap.add_argument("--runs-root", default="runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("dsagent.core.splitting").setLevel(
        logging.ERROR
    )  # the one-time test-split read is expected

    if not (DEFAULT_DIR / "manifest.json").exists():
        generate_all(DEFAULT_DIR)
    t0 = time.perf_counter()
    results = []
    for name in args.dataset or DEFAULT_DATASETS:
        print(f"== {name} ...", flush=True)
        res = collect_demo_1b(name, runs_root=args.runs_root, run_id=f"demo-{name}", n_trials=args.trials)
        results.append(res)
        lb, fin = res.leaderboard, res.final
        print(f"   leaderboard ({lb.metric}, {lb.scheme} folds, fingerprint {lb.cv_fingerprint}):")
        for r in lb.rows:
            print(
                f"     {r.rank}. {r.family:<14}{r.mean:>12.4f} +/- {r.std:<10.4f} train "
                f"{r.train_mean:>10.4f}  {r.ref}"
            )
        for key, c in res.curves.items():
            print(f"   [{key}] {c.recommendation.reason}")
        print(f"   learning curve: {res.learning.verdict}")
        print(f"   optuna: {res.optuna.summary}")
        print(f"   shap: {res.shap.summary}")
        print(f"   final: {fin.summary}")
        print(f"   ({res.seconds:.0f}s)", flush=True)

    out = Path(args.runs_root) / "demo" / "phase1b.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_page(results, title="Phase 1B demo"), encoding="utf-8")
    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s")
    print(f"Wrote: {out.resolve()}")
    print(f"Open it:  start {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
