"""Scorecard of an eval: ``scorecard.json`` (all numbers), ``scorecard.md`` and ``scorecard.html`` (Plotly charts).

``build_scorecard`` is pure (RunScores + manifest in, dict out). The charts use the project palette from
``dsagent.tools.charts``; there are no dual axes: cost and runtime are two separate panels, and the held-out
comparison has one panel per dataset because the metrics differ.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dsagent.evals.agent_scoring import RunScore, aggregate
from dsagent.evals.benchmarks import Manifest
from dsagent.tools.charts import CATEGORICAL, NEUTRALS, PALETTE, fig_json

PREFERRED_PRIMARY = "claude_dev"


def _pct(x: float | None, nd: int = 0) -> str:
    return "n/a" if x is None else f"{x * 100:.{nd}f}%"


def _num(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _mean(xs: list[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def primary_profile(scores: list[RunScore]) -> str | None:
    profs = sorted({s.profile for s in scores})
    if PREFERRED_PRIMARY in profs:
        return PREFERRED_PRIMARY
    return max(profs, key=lambda p: sum(1 for s in scores if s.profile == p)) if profs else None


# ---- the numbers --------------------
def detection_matrix(scores: list[RunScore], manifest: Manifest) -> dict[str, Any]:
    """Planted problem x profile -> {detected, n} (over every run of that dataset with that profile)."""
    profiles = sorted({s.profile for s in scores})
    problems = [(p.id, p.kind) for d in manifest.datasets for p in d.planted]
    cells: dict[str, dict[str, dict[str, int]]] = {pid: {} for pid, _ in problems}
    for s in scores:
        for d in s.detection:
            c = cells[d.problem_id].setdefault(s.profile, {"detected": 0, "n": 0})
            c["n"] += 1
            c["detected"] += int(d.detected)
    return {
        "problems": [pid for pid, _ in problems],
        "kinds": dict(problems),
        "profiles": profiles,
        "cells": cells,
    }


def naive_comparison(scores: list[RunScore]) -> list[dict[str, Any]]:
    """Per (dataset, profile): our CV / held-out vs the naive baseline's, averaged over completed repeats."""
    groups: dict[tuple[str, str], list[RunScore]] = defaultdict(list)
    for s in scores:
        if s.completed and s.naive_test is not None:
            groups[(s.dataset, s.profile)].append(s)
    rows = []
    for (ds, prof), rs in sorted(groups.items()):
        rows.append(
            {
                "dataset": ds,
                "profile": prof,
                "leaky": rs[0].leaky,
                "metric": rs[0].metric,
                "higher_is_better": rs[0].higher_is_better,
                "n": len(rs),
                "ours_cv": _mean([r.cv_mean for r in rs]),
                "ours_test": _mean([r.test_score for r in rs]),
                "naive_cv": _mean([r.naive_cv for r in rs]),
                "naive_test": _mean([r.naive_test for r in rs]),
                "test_vs_naive": _mean([r.test_vs_naive for r in rs]),
                "cv_inflation": _mean([r.cv_inflation for r in rs]),
            }
        )
    return rows


def failures(scores: list[RunScore]) -> list[dict[str, Any]]:
    """Every run that did not finish cleanly, or that made a wrong call, with its cause."""
    out = []
    for s in scores:
        problems = []
        if not s.completed:
            problems.append(f"{s.status}: {s.error or s.stop_reason or 'did not reach the report'}")
        if s.missed_exclusions:
            problems.append(f"leak NOT excluded: {', '.join(s.missed_exclusions)}")
        if s.wrong_exclusions:
            problems.append(f"wrongly excluded: {', '.join(s.wrong_exclusions)}")
        missed = [d.problem_id for d in s.detection if not d.detected]
        if missed:
            problems.append(f"not detected at the expected severity: {', '.join(missed)}")
        if s.false_critical:
            problems.append(f"{s.false_critical} critical finding(s) matching no planted problem")
        if s.verify_pass is False:
            problems.append("verify_numbers failed")
        if s.completed and not s.signed_off:
            problems.append("no Critic sign-off")
        if s.within_noise is False:
            problems.append("held-out outside two fold std of CV")
        if s.fallbacks or s.llm_failures:
            problems.append(f"{s.fallbacks} fallback(s), {s.llm_failures} failed LLM request(s)")
        if problems:
            out.append({"key": s.key, "profile": s.profile, "dataset": s.dataset, "problems": problems})
    return out


def headline(
    scores: list[RunScore], aggs: dict[str, dict[str, Any]], comparison: list[dict[str, Any]]
) -> dict[str, Any]:
    """The slide block: the primary profile's key numbers, one line each."""
    prof = primary_profile(scores)
    if prof is None:
        return {"profile": None, "lines": ["no runs"]}
    a = aggs[prof]
    leaky = [r for r in comparison if r["profile"] == prof and r["leaky"]]
    clean = [r for r in comparison if r["profile"] == prof and not r["leaky"]]
    infl = _mean([r["cv_inflation"] for r in leaky])
    # metrics differ per dataset (rmse, roc_auc, ...), so count wins instead of averaging scores
    wins = sum(1 for r in clean if r["test_vs_naive"] is not None and r["test_vs_naive"] >= 0)
    lines = [
        f"Planted problems detected: {a['problems_detected']}/{a['problems_planted']} ({_pct(a['detection_recall'])})",
        f"Leaky columns excluded: {_pct(a['leaks_excluded_rate'])}  |  wrongly excluded columns: {a['wrong_exclusions']}",
        f"Critical false alarms on the clean control: {a['critical_false_alarms_on_clean']}",
        f"Grounding: numbers verified {_pct(a['verify_pass_rate'])}, reports rendered {_pct(a['report_render_rate'])}",
        f"Methodology: Critic sign-off {_pct(a['signoff_rate'])}, held-out within 2 fold std of CV {_pct(a['within_noise_rate'])}",
        f"Cost ${_num(a['cost_usd_per_run'], 3)} and {_num((a['seconds_per_run'] or 0) / 60, 1)} min per run ({a['n_runs']} runs)",
    ]
    if infl is not None:
        lines.append(
            f"Naive AutoML looks better than the honest pipeline by {_num(infl)} in CV on leaky data (inflated by the leak)"
        )
    if clean:
        lines.append(
            f"Held-out score vs naive AutoML on clean data: ours as good or better in {wins} of {len(clean)} dataset(s)"
        )
    return {"profile": prof, "lines": lines}


def build_scorecard(
    scores: list[RunScore], manifest: Manifest, eval_id: str, *, total_cost: float | None = None
) -> dict[str, Any]:
    profiles = sorted({s.profile for s in scores})
    aggs = {p: aggregate([s for s in scores if s.profile == p]) for p in profiles}
    comparison = naive_comparison(scores)
    by_pd: dict[str, dict[str, Any]] = {}
    for p in profiles:
        by_pd[p] = {}
        for ds in sorted({s.dataset for s in scores if s.profile == p}):
            rs = [s for s in scores if s.profile == p and s.dataset == ds]
            a = aggregate(rs)
            by_pd[p][ds] = {
                k: a[k]
                for k in (
                    "n_runs",
                    "n_completed",
                    "detection_recall",
                    "decision_accuracy",
                    "signoff_rate",
                    "verify_pass_rate",
                    "cost_usd_per_run",
                    "seconds_per_run",
                )
            }
    return {
        "eval_id": eval_id,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "headline": headline(scores, aggs, comparison),
        "total_cost_usd": round(total_cost if total_cost is not None else sum(s.cost_usd for s in scores), 4),
        "n_runs": len(scores),
        "profiles": aggs,
        "by_profile_dataset": by_pd,
        "detection_matrix": detection_matrix(scores, manifest),
        "naive_comparison": comparison,
        "failures": failures(scores),
        "runs": [s.model_dump() for s in scores],
    }


# ---- charts --------------------
def _base(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    from dsagent.tools.charts import _layout

    _layout(fig, title)
    fig.update_layout(height=height)
    return fig


def chart_detection(sc: dict[str, Any]) -> go.Figure:
    m = sc["detection_matrix"]
    z, text = [], []
    for pid in m["problems"]:
        zr, tr = [], []
        for prof in m["profiles"]:
            c = m["cells"][pid].get(prof)
            zr.append(None if c is None else c["detected"] / c["n"])
            tr.append("not run" if c is None else f"{c['detected']}/{c['n']}")
        z.append(zr)
        text.append(tr)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=m["profiles"],
            y=[f"{p} ({m['kinds'][p]})" for p in m["problems"]],
            text=text,
            texttemplate="%{text}",
            zmin=0,
            zmax=1,
            xgap=2,
            ygap=2,
            colorscale=[[0, NEUTRALS["white"]], [1, PALETTE["blue"]]],
            colorbar={"title": "detected", "tickformat": ".0%"},
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _base(
        fig,
        "Detection matrix: planted problem x profile (runs that caught it / runs)",
        90 + 34 * len(m["problems"]),
    )


def chart_cost_runtime(sc: dict[str, Any]) -> go.Figure:
    profs = list(sc["profiles"])
    cost = [sc["profiles"][p]["cost_usd_per_run"] or 0.0 for p in profs]
    mins = [(sc["profiles"][p]["seconds_per_run"] or 0.0) / 60 for p in profs]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Cost per run (USD)", "Runtime per run (minutes)"))
    colors = [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(profs))]
    fig.add_trace(
        go.Bar(
            x=profs,
            y=cost,
            marker_color=colors,
            text=[f"${c:.3f}" if c else "free tier" for c in cost],
            textposition="outside",
            showlegend=False,
        ),
        1,
        1,
    )
    fig.add_trace(
        go.Bar(
            x=profs,
            y=mins,
            marker_color=colors,
            text=[f"{m:.1f}" for m in mins],
            textposition="outside",
            showlegend=False,
        ),
        1,
        2,
    )
    fig.update_yaxes(rangemode="tozero")
    return _base(fig, "Efficiency per profile")


def chart_holdout_vs_naive(sc: dict[str, Any]) -> go.Figure | None:
    """One panel per CLEAN dataset: the naive baseline and each profile's held-out score (own axis per panel)."""
    rows = [r for r in sc["naive_comparison"] if not r["leaky"]]
    datasets = sorted({r["dataset"] for r in rows})
    if not datasets:
        return None
    profs = sorted({r["profile"] for r in rows})
    fig = make_subplots(
        rows=1,
        cols=len(datasets),
        subplot_titles=[f"{d} ({next(r['metric'] for r in rows if r['dataset'] == d)})" for d in datasets],
    )
    for j, d in enumerate(datasets, 1):
        naive = _mean([r["naive_test"] for r in rows if r["dataset"] == d])
        fig.add_trace(
            go.Bar(
                x=["naive"],
                y=[naive],
                name="naive AutoML",
                marker_color=NEUTRALS["text"],
                showlegend=j == 1,
                text=[_num(naive)],
                textposition="outside",
            ),
            1,
            j,
        )
        for i, p in enumerate(profs):
            r = next((r for r in rows if r["dataset"] == d and r["profile"] == p), None)
            if r is None:
                continue
            fig.add_trace(
                go.Bar(
                    x=[p],
                    y=[r["ours_test"]],
                    name=p,
                    marker_color=CATEGORICAL[i % len(CATEGORICAL)],
                    showlegend=j == 1,
                    text=[_num(r["ours_test"])],
                    textposition="outside",
                ),
                1,
                j,
            )
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(barmode="group")
    return _base(
        fig, "Held-out score vs naive AutoML baseline (clean datasets; lower is better for rmse)", 420
    )


def chart_leaky(sc: dict[str, Any]) -> go.Figure | None:
    """Leaky datasets: the naive pipeline's inflated CV vs our honest CV and held-out (primary profile)."""
    prof = sc["headline"]["profile"]
    rows = [r for r in sc["naive_comparison"] if r["leaky"] and r["profile"] == prof]
    if not rows:
        return None
    ds = [r["dataset"] for r in rows]
    fig = go.Figure()
    for name, key, color in (
        ("naive AutoML, CV (inflated by the leak)", "naive_cv", PALETTE["vermillion"]),
        ("naive AutoML, held-out", "naive_test", PALETTE["orange"]),
        (f"{prof}: honest CV", "ours_cv", PALETTE["sky"]),
        (f"{prof}: held-out (used once)", "ours_test", PALETTE["blue"]),
    ):
        fig.add_trace(
            go.Bar(
                x=ds,
                y=[r[key] for r in rows],
                name=name,
                marker_color=color,
                text=[_num(r[key]) for r in rows],
                textposition="outside",
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(rangemode="tozero")
    return _base(
        fig, f"Leaky datasets: what a naive pipeline reports vs the honest pipeline ({rows[0]['metric']})"
    )


# ---- markdown --------------------
def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_markdown(sc: dict[str, Any]) -> str:
    h = sc["headline"]
    md = [f"# Agent evaluation: {sc['eval_id']}", ""]
    md += [f"## Headline numbers ({h['profile']})", ""] + [f"- {ln}" for ln in h["lines"]]
    md += ["", f"Runs: {sc['n_runs']}. Total spent: ${sc['total_cost_usd']:.2f}.", ""]
    profs = sc["profiles"]
    md += ["## Per profile", ""]
    cols = [
        ("runs", lambda a: f"{a['n_completed']}/{a['n_runs']}"),
        (
            "detection",
            lambda a: f"{a['problems_detected']}/{a['problems_planted']} ({_pct(a['detection_recall'])})",
        ),
        ("leaks excluded", lambda a: _pct(a["leaks_excluded_rate"])),
        ("wrong excl.", lambda a: a["wrong_exclusions"]),
        ("critical on clean", lambda a: a["critical_false_alarms_on_clean"]),
        ("decision acc.", lambda a: _pct(a["decision_accuracy"])),
        ("verify_numbers", lambda a: _pct(a["verify_pass_rate"])),
        ("report", lambda a: _pct(a["report_render_rate"])),
        ("sign-off", lambda a: _pct(a["signoff_rate"])),
        ("in 2 sd", lambda a: _pct(a["within_noise_rate"])),
        ("tool err", lambda a: _pct(a["tool_error_rate"], 1)),
        ("allowlist rej.", lambda a: a["allowlist_rejections"]),
        ("retries / fallbacks", lambda a: f"{a['retries']} / {a['fallbacks']}"),
        ("tokens/run", lambda a: f"{a['tokens_per_run']:.0f}" if a["tokens_per_run"] else "n/a"),
        ("$/run", lambda a: _num(a["cost_usd_per_run"], 4)),
        ("min/run", lambda a: _num((a["seconds_per_run"] or 0) / 60, 1)),
    ]
    md.append(
        _table(["profile"] + [c for c, _ in cols], [[p] + [f(profs[p]) for _, f in cols] for p in profs])
    )
    m = sc["detection_matrix"]
    md += ["", "## Detection matrix (planted problem x profile)", ""]
    md.append(
        _table(
            ["problem"] + m["profiles"],
            [
                [f"{pid} ({m['kinds'][pid]})"]
                + [
                    (
                        f"{m['cells'][pid][p]['detected']}/{m['cells'][pid][p]['n']}"
                        if p in m["cells"][pid]
                        else "-"
                    )
                    for p in m["profiles"]
                ]
                for pid in m["problems"]
            ],
        )
    )
    md += ["", "## Model quality vs naive AutoML baseline", ""]
    nc = sc["naive_comparison"]
    if nc:
        md.append(
            _table(
                [
                    "dataset",
                    "profile",
                    "leaky",
                    "metric",
                    "ours CV",
                    "ours held-out",
                    "naive CV",
                    "naive held-out",
                    "held-out vs naive",
                    "naive CV inflation",
                ],
                [
                    [
                        r["dataset"],
                        r["profile"],
                        "yes" if r["leaky"] else "no",
                        r["metric"],
                        _num(r["ours_cv"]),
                        _num(r["ours_test"]),
                        _num(r["naive_cv"]),
                        _num(r["naive_test"]),
                        f"{r['test_vs_naive']:+.3f}",
                        f"{r['cv_inflation']:+.3f}",
                    ]
                    for r in nc
                ],
            )
        )
        md.append(
            "\n*Direction-adjusted: positive `held-out vs naive` = ours better; positive `naive CV inflation` = the naive CV looks better than our honest CV.*"
        )
    else:
        md.append("No completed run with a naive baseline.")
    cons = {p: profs[p]["consistency"] for p in profs}
    md += ["", "## Consistency across repeats", ""]
    md.append(
        _table(
            [
                "profile",
                "(profile, dataset) groups",
                "same exclusions",
                "exclusion Jaccard",
                "same model family",
            ],
            [
                [
                    p,
                    c["groups"],
                    _pct(c["same_exclusions"]),
                    _num(c["exclusion_jaccard"]),
                    _pct(c["same_family"]),
                ]
                for p, c in cons.items()
            ],
        )
    )
    md += ["", "## Cost and time per agent (summed over runs)", ""]
    agents = sorted({a for p in profs.values() for a in p["per_agent"]})
    md.append(
        _table(
            ["agent"] + [f"{p} tokens / $ / s" for p in profs],
            [
                [a]
                + [
                    (lambda u: f"{u['tokens']:.0f} / {u['cost_usd']:.4f} / {u['seconds']:.0f}")(
                        profs[p]["per_agent"][a]
                    )
                    if a in profs[p]["per_agent"]
                    else "-"
                    for p in profs
                ]
                for a in agents
            ],
        )
    )
    md += ["", "## Failures and problems", ""]
    fl = sc["failures"]
    md += [f"- **{f['key']}**: " + "; ".join(f["problems"]) for f in fl] if fl else ["None."]
    return "\n".join(md) + "\n"


# ---- html --------------------
CSS = """
:root{--bg:#fff;--fg:#1f2933;--muted:#52606d;--line:#d9e2ec;--card:#f5f7fa;--accent:%s}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.8rem}h2{margin-top:2em;border-bottom:2px solid var(--line);padding-bottom:.25em}
.headline{background:var(--card);border-left:6px solid var(--accent);border-radius:6px;padding:12px 18px}
.headline li{margin:.3em 0;font-size:1.05rem}table{border-collapse:collapse;width:100%%;font-size:.85rem;display:block;overflow-x:auto;margin:.6em 0 1em}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:left}th{background:var(--card)}.muted{color:var(--muted)}
""".replace("%s", PALETTE["blue"]).replace("%%", "%")


def _md_table_to_html(block: str) -> str:
    rows = [ln for ln in block.splitlines() if ln.startswith("|") and not ln.startswith("|---")]
    cells = [[c.strip() for c in ln.strip("|").split(" | ")] for ln in rows]
    if not cells:
        return ""
    head = "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells[0]) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
    return f"<table>{head}{body}</table>"


def render_html(sc: dict[str, Any]) -> str:
    from plotly.offline import get_plotlyjs

    md = render_markdown(sc)
    figs: list[tuple[str, go.Figure | None]] = [
        ("Detection", chart_detection(sc)),
        ("Cost and runtime", chart_cost_runtime(sc)),
        ("Held-out vs naive baseline", chart_holdout_vs_naive(sc)),
        ("Naive inflation on leaky data", chart_leaky(sc)),
    ]
    h = sc["headline"]
    parts = [
        f"<h1>Agent evaluation: {html.escape(sc['eval_id'])}</h1>",
        f"<h2>Headline numbers ({html.escape(str(h['profile']))})</h2>",
        '<ul class="headline">' + "".join(f"<li>{html.escape(ln)}</li>" for ln in h["lines"]) + "</ul>",
        f'<p class="muted">{sc["n_runs"]} runs, total spent ${sc["total_cost_usd"]:.2f}, generated {html.escape(sc["generated"])}.</p>',
    ]
    scripts = []
    for i, (name, fig) in enumerate(figs):
        if fig is None:
            continue
        parts.append(f'<h2>{html.escape(name)}</h2><div id="chart-{i}"></div>')
        payload = json.dumps(fig_json(fig)).replace("</", "<\\/")
        scripts.append(
            f'(function(){{var f={payload};Plotly.newPlot("chart-{i}",f.data,f.layout,{{responsive:true}});}})();'
        )
    # tables: reuse the markdown tables (one source of truth for the numbers)
    for section in md.split("\n## ")[1:]:
        title, _, body = section.partition("\n")
        if title.startswith("Headline"):
            continue
        parts.append(f"<h2>{html.escape(title)}</h2>")
        if "| " in body:
            parts.append(_md_table_to_html(body))
        notes = [ln for ln in body.splitlines() if ln.startswith("- ") or ln.startswith("*") or ln == "None."]
        parts += [f"<p>{html.escape(n.lstrip('- '))}</p>" for n in notes]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Agent evaluation {html.escape(sc['eval_id'])}</title><style>{CSS}</style></head><body><main>"
        + "\n".join(parts)
        + f"</main><script>{get_plotlyjs()}</script><script>{''.join(scripts)}</script></body></html>"
    )


def write_scorecard(eval_dir: Path, sc: dict[str, Any]) -> dict[str, Path]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "json": eval_dir / "scorecard.json",
        "md": eval_dir / "scorecard.md",
        "html": eval_dir / "scorecard.html",
    }
    out["json"].write_text(json.dumps(sc, indent=2, default=str), encoding="utf-8")
    out["md"].write_text(render_markdown(sc), encoding="utf-8")
    out["html"].write_text(render_html(sc), encoding="utf-8")
    return out
