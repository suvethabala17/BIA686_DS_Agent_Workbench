"""Run the clustering benchmarks (planted segments, overlapping segments, pure noise) and score them.

    uv run python scripts/run_cluster_evals.py --profiles autopilot,claude_dev --max-usd 0.50

Writes ``evals/results/<eval-id>/clustering.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from dsagent.evals.benchmarks import DEFAULT_DIR, generate_all
from dsagent.evals.clustering_eval import evaluate, markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="autopilot,claude_dev")
    ap.add_argument("--eval-id", default="phase9-clustering")
    ap.add_argument("--results-dir", default=str(Path("evals") / "results"))
    ap.add_argument("--data-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--max-usd", type=float, default=0.50)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING)
    load_dotenv()  # fills os.environ only; key values are never printed
    data_dir = Path(args.data_dir)
    if not (data_dir / "segments_four.csv").exists():
        generate_all(data_dir)
    out = Path(args.results_dir) / args.eval_id
    out.mkdir(parents=True, exist_ok=True)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    scores = evaluate(profiles, data_dir, out, max_usd=args.max_usd)
    (out / "clustering.json").write_text(
        json.dumps([s.model_dump() for s in scores], indent=1), encoding="utf-8"
    )
    (out / "clustering.md").write_text(markdown(scores), encoding="utf-8")
    sys.stdout.write(markdown(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
