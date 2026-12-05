"""Phase 1A demo: load -> split -> profile -> quality on one benchmark, then write an HTML page.

    uv run python scripts/demo_phase1a.py                      # leaky_churn
    uv run python scripts/demo_phase1a.py --dataset temporal_default
    uv run python scripts/demo_phase1a.py --list

Output: runs/demo/phase1a.html (open it in a browser; it is self-contained and works offline).
"""

from __future__ import annotations

import argparse
import logging
import sys

from dsagent.evals.benchmarks import DEFAULT_DIR, generate_all, load_manifest
from dsagent.evals.demo import run_demo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="leaky_churn", help="benchmark name (see --list)")
    ap.add_argument("--list", action="store_true", help="list benchmark names and exit")
    ap.add_argument("--runs-root", default="runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if not (DEFAULT_DIR / "manifest.json").exists():
        generate_all(DEFAULT_DIR)
    manifest = load_manifest(DEFAULT_DIR)
    if args.list:
        for d in manifest.prediction():
            print(f"{d.name:20s} {d.task_type:11s} {d.description}")
        return 0

    res = run_demo(args.dataset, data_dir=DEFAULT_DIR, runs_root=args.runs_root)
    caught = sum(d.caught for d in res.detections)
    print(f"Dataset: {args.dataset}; planted detections caught: {caught}/{len(res.detections)}")
    print(f"Charts: {res.n_charts}; tool calls recorded: {len(res.state.tool_calls)}")
    print(f"Wrote: {res.html_path.resolve()}")
    print(f"Open it:  start {res.html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
