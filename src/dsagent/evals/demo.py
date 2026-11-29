"""Phase 1A demo: loading -> split -> profiling -> quality on one benchmark, rendered to a single HTML page.

The page is fully self-contained (Plotly.js is inlined), so it opens offline by double-clicking the file.
Every number on it comes from a tool output; nothing is computed here except layout.
"""

from __future__ import annotations

import html
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from plotly.offline import get_plotlyjs

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.core.state import RunState
from dsagent.evals.benchmarks import BenchmarkSpec, generate_all, load_manifest
from dsagent.evals.detection import Detection, run_issue_tools, score
from dsagent.tools import charts as C
from dsagent.tools import profiling as P
from dsagent.tools.common import IssueOutput

_SEV_LABEL = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM", "low": "LOW", "info": "INFO"}


@dataclass
class DemoResult:
    state: RunState
    html_path: Path
    n_charts: int
    detections: list[Detection]


def run_demo(
    dataset: str = "leaky_churn",
    *,
    data_dir: str | Path = Path("data") / "benchmarks",
    runs_root: str | Path = "runs",
    run_id: str = "demo",
    out_name: str = "phase1a.html",
) -> DemoResult:
    """Run the Phase 1A pipeline on one benchmark and write ``<runs_root>/<run_id>/<out_name>``."""
    data_dir, runs_root = Path(data_dir), Path(runs_root)
    if not (data_dir / "manifest.json").exists():
        generate_all(data_dir)
    spec = load_manifest(data_dir).get(dataset)

    run_dir = runs_root / run_id
    if run_dir.exists():  # a demo run is disposable; start clean so the page reflects this execution only
        shutil.rmtree(run_dir)
    state = create_run(
        data_dir / spec.file,
        goal=f"Phase 1A demo on {spec.name}",
        target=spec.target,
        time_column=spec.time_column,
        runs_root=runs_root,
        run_id=run_id,
    )
    ctx = ToolContext.from_run(state, runs_root, agent="demo")

    prof = P.profile_dataset(ctx, P.ProfileDatasetInput())
    task = P.detect_task_type(ctx, P.DetectTaskTypeInput())
    sugg = P.suggest_targets(ctx, P.SuggestTargetsInput(goal_text=state.goal.text))
    dist = P.target_distribution(ctx, P.TargetDistributionInput())
    assoc = P.association_with_target(ctx, P.AssociationInput())
    issue_outs = run_issue_tools(ctx)

    numeric = [c for c in ctx.columns_of("numeric")][:1]
    cats = [c for c in ctx.columns_of("categorical")][:1]
    charts: list[C.ChartOutput] = [C.target_distribution_chart(ctx, C.TargetChartInput())]
    charts += [C.histogram(ctx, C.HistogramInput(column=c)) for c in numeric]
    charts += [C.bar_top_k(ctx, C.BarTopKInput(column=c)) for c in cats]
    charts.append(C.missingness_matrix(ctx, C.MissingnessInput()))
    if len(ctx.columns_of("numeric", "boolean", exclude_target=False)) >= 2:
        charts.append(C.correlation_heatmap(ctx, C.CorrelationInput()))

    detections, _ = score(spec, issue_outs)

    page = _render(spec, state, prof, task, sugg, dist, assoc, issue_outs, charts, detections)
    out = run_dir / out_name
    out.write_text(page, encoding="utf-8")
    return DemoResult(state, out, len(charts), detections)


# ---- rendering ------------------------------------------------------------------------------------------
# Accent colors come from the single chart palette (tools/charts.py); only neutrals are defined here.
_CSS = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#5b6572;--line:#d9dee5;--card:#f6f8fa;
--accent:@BLUE@;--warn:@VERMILLION@}
@media (prefers-color-scheme:dark){:root{--bg:#14171b;--fg:#e6e9ed;--muted:#9aa5b1;--line:#2b323a;
--card:#1c2127;--accent:@SKY@;--warn:@ORANGE@}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.6rem;margin:0 0 4px}
h2{font-size:1.15rem;margin:36px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
p.sub{color:var(--muted);margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:10px 0}
.card .tool{font:12px ui-monospace,Consolas,monospace;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11.5px;font-weight:700;
letter-spacing:.03em;border:1.5px solid var(--fg)}
.sev-critical{background:var(--fg);color:var(--bg)}.sev-high{border-style:double;border-width:3px}
.sev-medium{}.sev-low{border-style:dashed;font-weight:500}.sev-info{border-style:dotted;font-weight:500}
.yes{color:var(--accent);font-weight:700}.no{color:var(--warn);font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px}
.chart{min-height:300px}
.chartcard{background:#fff;border:1px solid var(--line);border-radius:8px;padding:6px;margin:0}
.warn{border-left:4px solid var(--warn)}code{font:12.5px ui-monospace,Consolas,monospace}
@media (max-width:560px){.grid{grid-template-columns:1fr}}
"""
for _name, _hex in C.PALETTE.items():
    _CSS = _CSS.replace(f"@{_name.upper()}@", _hex)


def _e(x: object) -> str:
    return html.escape(str(x))


def _badge(sev: str) -> str:
    return f'<span class="badge sev-{_e(sev)}">{_SEV_LABEL.get(sev, _e(sev).upper())}</span>'


def _card(tool: str, out_id: str | None, summary: str) -> str:
    return f'<div class="card"><div class="tool">{_e(tool)} &rarr; {_e(out_id)}</div>{_e(summary)}</div>'


def _issues_table(out: IssueOutput) -> str:
    if not out.issues:
        return ""
    rows = "".join(
        f"<tr><td>{_badge(i.severity)}</td><td><code>{_e(i.kind)}</code></td>"
        f"<td>{_e(', '.join(i.columns) or '(dataset)')}</td>"
        f"<td>{_e(i.message)}{' <em>(possible)</em>' if i.confidence == 'possible' else ''}</td></tr>"
        for i in out.issues
    )
    head = "<tr><th>Severity</th><th>Kind</th><th>Columns</th><th>What the tool found</th></tr>"
    return f"<table>{head}{rows}</table>"


def _render(
    spec: BenchmarkSpec, state: RunState, prof, task, sugg, dist, assoc, issue_outs, charts, detections
) -> str:
    ds, sp = state.dataset, state.dataset.split
    assert sp is not None
    parts: list[str] = []
    parts.append(f"<h1>Phase 1A demo: {_e(spec.name)}</h1>")
    parts.append(
        f'<p class="sub">{_e(spec.description)} Run <code>{_e(state.run_id)}</code>. '
        "Every number below is a deterministic tool output; no LLM was involved.</p>"
    )

    parts.append("<h2>1. Loading and held-out split</h2>")
    parts.append(
        "<table>"
        f"<tr><th>File</th><td>{_e(ds.filename)} (sha256 <code>{_e(ds.sha256[:16])}&hellip;</code>)</td></tr>"
        f"<tr><th>Rows / columns</th><td>{ds.n_rows_original} original, {ds.n_rows_used} used, "
        f"{ds.n_cols} columns{' (sampled)' if ds.sampled else ''}</td></tr>"
        f"<tr><th>Target / task</th><td><code>{_e(ds.target)}</code> / {_e(ds.task_type)}"
        f"{'; time column <code>' + _e(ds.time_column) + '</code>' if ds.time_column else ''}</td></tr>"
        f"<tr><th>Split</th><td>{_e(sp.strategy)}: {sp.n_train} train / {sp.n_test} test (seed {sp.seed}); "
        f"test sha256 <code>{_e(sp.test_sha256[:16])}&hellip;</code>; "
        f"final evaluation used: {_e(sp.final_eval_done)}</td></tr>"
        "</table>"
    )
    for w in state.warnings:
        parts.append(f'<div class="card warn"><b>{_e(w.code)}</b>: {_e(w.message)}</div>')
    parts.append(
        '<p class="sub">All tools below ran on the train split only; the test split was never opened.</p>'
    )

    parts.append("<h2>2. Profiling</h2>")
    parts += [
        _card("profile_dataset", prof.output_id, prof.summary),
        _card("detect_task_type", task.output_id, task.summary),
        _card("suggest_targets", sugg.output_id, sugg.summary),
        _card("target_distribution", dist.output_id, dist.summary),
        _card("association_with_target", assoc.output_id, assoc.summary),
    ]
    rows = "".join(
        f"<tr><td>{_e(c.name)}</td><td>{_e(c.semantic_type)}</td>"
        f"<td class='num'>{c.n_missing} ({c.pct_missing:.1%})</td><td class='num'>{c.n_unique}</td></tr>"
        for c in prof.columns
    )
    parts.append(
        f"<table><tr><th>Column</th><th>Type</th><th>Missing</th><th>Distinct</th></tr>{rows}</table>"
    )
    arows = "".join(
        f"<tr><td>{_e(r.column)}</td><td class='num'>{r.mutual_info:.4f}</td>"
        f"<td>{_e(r.association_kind)}</td><td class='num'>{r.association:.3f}</td></tr>"
        for r in assoc.rows[:12]
    )
    parts.append(
        "<table><tr><th>Feature (top 12 by mutual information)</th><th>MI (nats)</th><th>Measure</th>"
        f"<th>Association</th></tr>{arows}</table>"
    )

    parts.append("<h2>3. Data quality and leakage findings</h2>")
    for name, out in issue_outs.items():
        parts.append(_card(name, out.output_id, out.summary))
        parts.append(_issues_table(out))

    parts.append("<h2>4. Charts</h2><div class='grid'>")
    for i in range(len(charts)):
        parts.append(f"<div class='chartcard'><div id='chart{i}' class='chart'></div></div>")
    parts.append("</div>")

    parts.append("<h2>5. Planted problems vs. what the tools found</h2>")
    if detections:
        drows = "".join(
            f"<tr><td>{_e(d.problem.kind)}</td><td>{_e(', '.join(d.problem.columns) or '(dataset)')}</td>"
            f"<td><code>{_e(d.expectation.tool)}</code></td>"
            f"<td class='{'yes' if d.caught else 'no'}'>{'caught' if d.caught else 'MISSED'}</td></tr>"
            for d in detections
        )
        parts.append(
            f"<table><tr><th>Planted</th><th>Column(s)</th><th>Detector</th><th>Result</th></tr>{drows}</table>"
        )
    else:
        crit = [i for o in issue_outs.values() for i in o.issues if i.severity == "critical"]
        verdict = (
            "no critical flags (as required)" if not crit else f"{len(crit)} CRITICAL flag(s): unexpected"
        )
        parts.append(f"<p>Control dataset: nothing planted; tools raised {verdict}.</p>")

    fig_json = [json.dumps(c.figure).replace("</", "<\\/") for c in charts]
    script = "".join(
        f"var f{i}={fj};"
        f"Plotly.newPlot('chart{i}',f{i}.data,f{i}.layout,{{responsive:true,displaylogo:false}});"
        for i, fj in enumerate(fig_json)
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Phase 1A demo - {_e(spec.name)}</title><style>{_CSS}</style></head><body><main>"
        + "".join(parts)
        + f"</main><script>{get_plotlyjs()}</script><script>{script}</script></body></html>"
    )
