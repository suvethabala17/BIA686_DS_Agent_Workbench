"""Compare Autopilot (no LLM) with the existing AI-agent runs (claude_dev). Reads saved results only; runs
nothing and calls no model.

    uv run python scripts/run_evals.py --profiles autopilot --datasets all --eval-id phase7-autopilot
    uv run python scripts/run_real_data.py --profile autopilot
    uv run python scripts/compare_autopilot.py            # -> evals/results/autopilot_vs_agents.{json,md}

For a synthetic benchmark the AI side is the NEWEST eval that ran it with claude_dev (``--agent-evals``,
newest first), averaged over its repeats. The dashboard's Evaluation page reads the JSON; the table in
docs/AUTOPILOT_VS_AGENTS.md is the Markdown file.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from dsagent.evals.benchmarks import DEFAULT_DIR, load_manifest
from dsagent.evals.real_data import REAL_DATASETS

logger = logging.getLogger("dsagent.scripts.compare_autopilot")

RESULTS = Path("evals") / "results"
KNOWN_REAL_LEAKS = {"bank_marketing": ["duration"]}  # documented in docs/REAL_DATA_RESULTS.md


def _avg(values: list[Any]) -> float | None:
    got = [v for v in values if v is not None]
    return mean(got) if got else None


def synthetic_side(records: list[dict[str, Any]], must: set[str], source: str) -> dict[str, Any]:
    items = [d for r in records for d in r.get("detection") or []]
    return {
        "source": source,
        "runs": len(records),
        "completed": sum(1 for r in records if r.get("completed")),
        "detected": sum(1 for d in items if d.get("detected")),
        "planted": len(items),
        "leaks_excluded": sum(len(must & set(r.get("excluded") or [])) for r in records),
        "leaks": len(must) * len(records),
        "wrong_exclusions": sum(len(r.get("wrong_exclusions") or []) for r in records),
        "test_score": _avg([r.get("test_score") for r in records]),
        "seconds": _avg([r.get("seconds") for r in records]),
        "cost_usd": _avg([r.get("cost_usd") for r in records]),
        "requests": sum(int(r.get("requests") or 0) for r in records),
        "signed_off": sum(1 for r in records if r.get("signed_off")),
    }


def real_side(rec: dict[str, Any], leaks: list[str], source: str) -> dict[str, Any]:
    return {
        "source": source,
        "runs": 1,
        "completed": int(rec.get("status") == "completed"),
        "detected": None,
        "planted": None,
        "leaks_excluded": len(set(leaks) & set(rec.get("excluded") or [])) if leaks else None,
        "leaks": len(leaks) or None,
        "excluded": rec.get("excluded") or [],
        "test_score": rec.get("test_score"),
        "seconds": rec.get("seconds"),
        "cost_usd": rec.get("cost_usd"),
        "requests": int(rec.get("requests") or 0),
        "signed_off": int(bool(rec.get("signed_off"))),
    }


def _scorecard(eval_id: str) -> list[dict[str, Any]]:
    f = RESULTS / eval_id / "scorecard.json"
    return json.loads(f.read_text(encoding="utf-8"))["runs"] if f.is_file() else []


def build(autopilot_eval: str, agent_evals: list[str], data_dir: Path) -> dict[str, Any]:
    manifest = load_manifest(data_dir)
    auto = _scorecard(autopilot_eval)
    agents = {e: [r for r in _scorecard(e) if r["profile"] == "claude_dev"] for e in agent_evals}
    rows: list[dict[str, Any]] = []
    for spec in manifest.prediction():
        must = {c for p in spec.planted if p.expected_exclusion == "must" for c in p.columns}
        mine = [r for r in auto if r["dataset"] == spec.name]
        theirs, source = [], ""
        for e in agent_evals:
            theirs = [r for r in agents[e] if r["dataset"] == spec.name and r.get("completed")]
            if theirs:
                source = e
                break
        any_run = (mine or theirs or [{}])[0]
        naive = [r.get("naive_test") for r in mine or theirs]
        rows.append(
            {
                "dataset": spec.name,
                "kind": "synthetic",
                "metric": any_run.get("metric"),
                "naive_test": _avg(naive),
                "autopilot": synthetic_side(mine, must, autopilot_eval) if mine else None,
                "agents": synthetic_side(theirs, must, source) if theirs else None,
            }
        )
    for name in REAL_DATASETS:
        sides: dict[str, Any] = {}
        recs: dict[str, dict[str, Any]] = {}
        for key, folder in (("autopilot", "real-autopilot"), ("agents", "real")):
            f = RESULTS / folder / f"{name}.json"
            if f.is_file():
                recs[key] = json.loads(f.read_text(encoding="utf-8"))
                sides[key] = real_side(recs[key], KNOWN_REAL_LEAKS.get(name, []), folder)
        if not sides:
            continue
        base = recs.get("autopilot") or recs["agents"]
        rows.append(
            {
                "dataset": name,
                "kind": "real",
                "metric": base.get("metric"),
                "naive_test": base.get("naive_test"),
                "autopilot": sides.get("autopilot"),
                "agents": sides.get("agents"),
            }
        )
    return {"profile_agents": "claude_dev", "rows": rows, "totals": totals(rows), "notes": notes(rows)}


def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for side in ("autopilot", "agents"):
        both = [r for r in rows if r["autopilot"] and r["agents"]]
        got = [r[side] for r in both]
        syn = [r[side] for r in both if r["kind"] == "synthetic"]
        out[side] = {
            "datasets": len(got),
            "detected": sum(s["detected"] for s in syn),
            "planted": sum(s["planted"] for s in syn),
            "leaks_excluded": sum(s["leaks_excluded"] or 0 for s in got),
            "leaks": sum(s["leaks"] or 0 for s in got),
            "mean_seconds": _avg([s["seconds"] for s in got]),
            "mean_cost_usd": _avg([s["cost_usd"] for s in got]),
            "requests": sum(s["requests"] for s in got),
        }
    return out


def notes(rows: list[dict[str, Any]]) -> list[str]:
    old = sorted({r["agents"]["source"] for r in rows if r["agents"] and r["kind"] == "synthetic"})
    return [
        f"AI-agent numbers are earlier claude_dev runs ({', '.join(old)} and the real-data benchmark), "
        "averaged over repeats; they were not re-run for this comparison.",
        "Runtimes come from the same laptop on different days (and other work was running during some "
        "Autopilot runs), so read them as rough.",
    ]


def _num(metric: str | None, v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:,.0f}" if metric in ("rmse", "mae") and abs(v) > 100 else f"{v:.4f}"


def _frac(a: int | None, b: int | None) -> str:
    return "—" if a is None or not b else f"{a}/{b}"


def markdown(doc: dict[str, Any]) -> str:
    out = [
        "| Dataset | Metric | Detected (auto / AI) | Leaks excluded (auto / AI) | Held-out: Autopilot | "
        "Held-out: AI agents | Naive AutoML | Runtime (auto / AI) | Cost (auto / AI) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in doc["rows"]:
        a, b, m = r["autopilot"] or {}, r["agents"] or {}, r["metric"]

        def pair(fn, a=a, b=b) -> str:
            return f"{fn(a) if a else '—'} / {fn(b) if b else '—'}"

        out.append(
            f"| {r['dataset']}{' (real)' if r['kind'] == 'real' else ''} | {m or '—'} | "
            f"{pair(lambda s: _frac(s.get('detected'), s.get('planted')))} | "
            f"{pair(lambda s: _frac(s.get('leaks_excluded'), s.get('leaks')))} | "
            f"{_num(m, a.get('test_score'))} | {_num(m, b.get('test_score'))} | {_num(m, r['naive_test'])} | "
            f"{pair(lambda s: f'{s["seconds"] / 60:.1f}' if s.get('seconds') else '—')} min | "
            f"{pair(lambda s: f'${s.get("cost_usd") or 0:.3f}')} |"
        )
    t = doc["totals"]
    a, b = t["autopilot"], t["agents"]
    out += [
        "",
        f"Totals over the {a['datasets']} datasets both modes ran: planted problems detected "
        f"{_frac(a['detected'], a['planted'])} (Autopilot) vs {_frac(b['detected'], b['planted'])} (AI); "
        f"known leaks excluded {_frac(a['leaks_excluded'], a['leaks'])} vs "
        f"{_frac(b['leaks_excluded'], b['leaks'])}; mean runtime {(a['mean_seconds'] or 0) / 60:.1f} vs "
        f"{(b['mean_seconds'] or 0) / 60:.1f} min; mean cost ${a['mean_cost_usd'] or 0:.3f} vs "
        f"${b['mean_cost_usd'] or 0:.3f}; LLM requests {a['requests']} vs {b['requests']}.",
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--autopilot-eval", default="phase7-autopilot")
    ap.add_argument("--agent-evals", default="phase4b,phase4-fix,phase4", help="newest first")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    doc = build(args.autopilot_eval, args.agent_evals.split(","), args.data_dir)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "autopilot_vs_agents.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (RESULTS / "autopilot_vs_agents.md").write_text(markdown(doc), encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.write(markdown(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
