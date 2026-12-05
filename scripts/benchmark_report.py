"""Print how the quality/leakage tools score against every benchmark's ground-truth manifest.

    uv run python scripts/benchmark_report.py

Regenerates data/benchmarks/ if missing, runs load -> split -> tools (on TRAIN) per dataset in a temp
directory, and prints a table: planted problem / expected detector / caught yes-no, plus unexpected
critical flags.
"""

from __future__ import annotations

import logging
import sys
import tempfile

from dsagent.evals.benchmarks import DEFAULT_DIR, generate_all, load_manifest
from dsagent.evals.detection import evaluate_benchmark


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    if not (DEFAULT_DIR / "manifest.json").exists():
        generate_all(DEFAULT_DIR)
    manifest = load_manifest(DEFAULT_DIR)
    rows: list[tuple[str, str, str, str, str]] = []
    problems = 0
    with tempfile.TemporaryDirectory() as runs:
        for spec in manifest.prediction():
            res = evaluate_benchmark(spec, DEFAULT_DIR, runs)
            if not spec.planted:
                crit = len(res.criticals)
                rows.append(
                    (
                        spec.name,
                        "(none: clean control)",
                        "no critical flags expected",
                        "-",
                        "yes" if crit == 0 else f"NO ({crit} critical)",
                    )
                )
                problems += crit
            for d in res.detections:
                cols = ", ".join(d.problem.columns) or "(dataset)"
                found = d.matched.severity if d.matched else "-"
                rows.append(
                    (
                        spec.name,
                        f"{d.problem.kind}: {cols}",
                        d.expectation.tool,
                        found,
                        "yes" if d.caught else "NO",
                    )
                )
                problems += not d.caught
            for tool, issue in res.unexpected_criticals:
                rows.append(
                    (spec.name, "(unplanted)", f"{tool}: {issue.columns}", "critical", "FALSE POSITIVE")
                )
                problems += 1

    headers = ("dataset", "planted problem", "detector / expectation", "severity", "caught?")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))
    print(line)
    print("-" * len(line))
    last = None
    for r in rows:
        shown = ("" if r[0] == last else r[0],) + r[1:]
        last = r[0]
        print("  ".join(c.ljust(w) for c, w in zip(shown, widths, strict=True)))
    n_det = sum(r[4] in ("yes", "NO") and r[1] != "(none: clean control)" for r in rows)
    print(
        f"\n{n_det - sum(r[4] == 'NO' for r in rows)}/{n_det} planted detections caught; "
        f"{'no ' if problems == 0 else ''}problems" + (f": {problems}" if problems else "")
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
