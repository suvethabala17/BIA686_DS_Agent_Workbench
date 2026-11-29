"""Phase 1B demo: baseline -> model comparison -> tuning diagnostics -> Optuna -> SHAP -> final evaluation.

A developer test report, not the product UI: plain styling, every chart from a tool, every number from a tool
output (this module only formats them). The held-out test split is read exactly once, at the very end.

Chosen model: the leaderboard's selection, i.e. best by CV with the one-standard-error rule toward the simpler
model (any family, linear included). The explainer is picked per family (TreeExplainer or exact linear SHAP).
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from plotly.offline import get_plotlyjs

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.core.state import RunState
from dsagent.evals.benchmarks import DEFAULT_DIR, generate_all, load_manifest
from dsagent.evals.demo import _CSS, _e
from dsagent.tools import charts as C
from dsagent.tools import explain as E
from dsagent.tools import modeling as M
from dsagent.tools import tuning as T

TREE_FAMILIES = ("random_forest", "lightgbm", "xgboost")


@dataclass
class Demo1BResult:
    dataset: str
    description: str
    state: RunState
    leaderboard: M.LeaderboardOutput
    final: M.FinalEvalOutput
    baseline: M.BaselineOutput
    curves: dict[str, T.ValidationCurveOutput]
    learning: T.LearningCurveOutput
    optuna: T.OptunaSearchOutput
    shap: E.ShapGlobalOutput
    shap_local: E.ShapLocalOutput
    chosen_ref: str
    chosen_note: str
    charts: list[tuple[str, dict]] = field(default_factory=list)  # (heading, plotly figure)
    chart_slots: dict[str, int] = field(default_factory=dict)  # section key -> chart indices, for layout
    timings: list[tuple[str, float]] = field(default_factory=list)
    html_path: Path | None = None

    @property
    def n_charts(self) -> int:
        return len(self.charts)

    @property
    def seconds(self) -> float:
        return sum(s for _, s in self.timings)


def collect_demo_1b(
    dataset: str,
    *,
    data_dir: str | Path = DEFAULT_DIR,
    runs_root: str | Path = "runs",
    run_id: str | None = None,
    n_trials: int = 15,
    quick: bool = False,
) -> Demo1BResult:
    """Run the whole Phase 1B pipeline on one benchmark. ``quick`` shrinks grids/trees for the test suite."""
    data_dir, runs_root = Path(data_dir), Path(runs_root)
    if not (data_dir / "manifest.json").exists():
        generate_all(data_dir)
    spec = load_manifest(data_dir).get(dataset)
    run_id = run_id or f"demo-{dataset}"
    if (runs_root / run_id).exists():
        shutil.rmtree(runs_root / run_id)  # a demo run is disposable
    state = create_run(
        data_dir / spec.file,
        goal=f"Phase 1B demo on {spec.name}",
        target=spec.target,
        time_column=spec.time_column,
        runs_root=runs_root,
        run_id=run_id,
    )
    ctx = ToolContext.from_run(state, runs_root, agent="demo")
    timings: list[tuple[str, float]] = []

    def timed(label: str, fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        timings.append((label, time.perf_counter() - t0))
        return out

    folds = 3 if quick else None  # None -> limits.split.cv_folds (5)
    trees = 40 if quick else 100
    charts: list[tuple[str, dict]] = []

    # 1. baselines ------------------------------------------------------------------------------------------
    base = timed("baseline (dummy + linear)", M.baseline, ctx, M.BaselineInput(folds=folds))

    # 2. model comparison -----------------------------------------------------------------------------------
    fits: dict[str, M.TrainCVOutput] = {}
    for fam in TREE_FAMILIES:
        fits[fam] = timed(
            f"train_cv {fam}",
            M.train_cv,
            ctx,
            M.TrainCVInput(family=fam, params={"n_estimators": trees}, folds=folds),
        )
    # 3. tuning diagnostics (LightGBM: fast, and it has all three knobs)
    # --------------------------------------
    base_params = {"learning_rate": 0.1}
    est_grid = [10, 25, 50, 100, 200] if quick else [10, 25, 50, 100, 150, 200, 300]
    depth_grid = [1, 2, 3, 5, 8] if quick else [1, 2, 3, 4, 5, 6, 8, 10]
    curves = {
        "n_estimators": timed(
            "validation_curve n_estimators",
            T.validation_curve,
            ctx,
            T.ValidationCurveInput(
                family="lightgbm", param="n_estimators", values=est_grid, params=base_params, folds=folds
            ),
        )
    }
    depth_base = {**base_params, "n_estimators": min(100, trees), "num_leaves": 255}  # let depth be the limit
    curves["max_depth"] = timed(
        "validation_curve max_depth",
        T.validation_curve,
        ctx,
        T.ValidationCurveInput(
            family="lightgbm", param="max_depth", values=depth_grid, params=depth_base, folds=folds
        ),
    )
    learning = timed(
        "learning_curve",
        T.learning_curve,
        ctx,
        T.LearningCurveInput(
            family="lightgbm",
            params={"n_estimators": min(100, trees), **base_params},
            fractions=[0.25, 0.5, 1.0] if quick else [0.1, 0.25, 0.5, 0.75, 1.0],
            folds=folds,
        ),
    )
    # 4. Optuna
    # -----------------------------------------------------------------------------------------------
    opt = timed(
        "optuna_search lightgbm",
        T.optuna_search,
        ctx,
        T.OptunaSearchInput(family="lightgbm", n_trials=min(n_trials, 30), folds=folds),
    )
    opt_plots = timed("optuna_plots", T.optuna_plots, ctx, T.OptunaPlotsInput(ref=opt.ref))

    # leaderboard over everything scored on the same folds
    lb = M.leaderboard(ctx, M.LeaderboardInput())
    bar = C.leaderboard_bar(ctx, C.LeaderboardBarInput())
    charts.append((bar.title, bar.figure))
    # The model is chosen by the leaderboard tool: best CV, one-standard-error rule toward the simpler model.
    # Its family is never restricted; the explainer adapts (TreeExplainer or linear coefficients).
    chosen = lb.selected_ref
    note = f"Chosen for explanation and final evaluation: {lb.selected_family} (ref {chosen}). " + (
        lb.selection_reason
    )
    spec_task = state.dataset.task_type
    if spec_task == "regression":
        o = C.residuals_cv(ctx, C.ResidualsInput(cv_ref=chosen))
        charts.append((o.title, o.figure))
    else:
        o = C.confusion_matrix_cv(ctx, C.ConfusionInput(cv_ref=chosen))
        charts.append((o.title, o.figure))
        if spec_task == "binary":
            r = C.roc_curve(ctx, C.RocInput(cv_ref=chosen))
            charts.append((r.title, r.figure))
    for key, c in curves.items():
        charts.append((f"Validation curve: {key}", c.figure))
    charts.append(("Learning curve", learning.figure))
    charts.append(("Optuna optimization history", opt_plots.history_figure))
    if opt_plots.importance_figure:
        charts.append(("Optuna parameter importance", opt_plots.importance_figure))

    # 5. SHAP
    # ---------------------------------------------------------------------------------------------------
    sg = timed(
        "shap_global", E.shap_global, ctx, E.ShapGlobalInput(cv_ref=chosen, max_rows=500 if quick else None)
    )
    sl = timed("shap_local", E.shap_local, ctx, E.ShapLocalInput(cv_ref=chosen, k=3))
    for fn, inp in (
        (C.shap_bar, C.ShapChartInput(ref=sg.ref)),
        (C.shap_beeswarm, C.ShapChartInput(ref=sg.ref)),
    ):
        o = fn(ctx, inp)
        charts.append((o.title, o.figure))

    # 6. final holdout evaluation: the ONLY place the test split is read
    # -------------------------------------------
    final = timed(
        "final_holdout_evaluation", M.final_holdout_evaluation, ctx, M.FinalEvalInput(cv_ref=chosen)
    )

    return Demo1BResult(
        dataset=dataset,
        description=spec.description,
        state=state,
        leaderboard=lb,
        final=final,
        baseline=base,
        curves=curves,
        learning=learning,
        optuna=opt,
        shap=sg,
        shap_local=sl,
        chosen_ref=chosen,
        chosen_note=note,
        charts=charts,
        timings=timings,
    )


def run_demo_1b(
    dataset: str,
    *,
    data_dir: str | Path = DEFAULT_DIR,
    runs_root: str | Path = "runs",
    run_id: str | None = None,
    n_trials: int = 15,
    quick: bool = False,
    out_name: str = "phase1b.html",
) -> Demo1BResult:
    """Run one dataset and write its own page to ``<runs_root>/<run_id>/<out_name>``."""
    res = collect_demo_1b(
        dataset, data_dir=data_dir, runs_root=runs_root, run_id=run_id, n_trials=n_trials, quick=quick
    )
    out = Path(runs_root) / res.state.run_id / out_name
    out.write_text(render_page([res], title=f"Phase 1B demo - {dataset}"), encoding="utf-8")
    res.html_path = out
    return res


# ---- rendering
# ------------------------------------------------------------------------------------------------
_EXTRA_CSS = """
.reco{border-left:4px solid var(--accent);background:var(--card);padding:10px 14px;margin:10px 0;
border-radius:4px}
.reco b.big{font-size:1.05rem}.muted{color:var(--muted)}
"""


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _f(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _params(p: dict) -> str:
    return _e(
        ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items()) or "defaults"
    )


def _chart_div(slot: list[int], title: str) -> str:
    i = slot[0]
    slot[0] += 1
    return f"<div class='chartcard'><div id='chart{i}' class='chart'></div></div><!--{_e(title)}-->"


def _reco(c: T.ValidationCurveOutput) -> str:
    r = c.recommendation
    if r.chose_simpler:
        head = (
            f"Recommended <b>{_e(r.param)} = {r.recommended_value:g}</b> "
            f"(best was {r.best_value:g}; {_e(r.metric)} {r.recommended_score:.4f} vs {r.best_score:.4f})"
        )
    else:
        head = (
            f"Recommended <b>{_e(r.param)} = {r.recommended_value:g}</b> "
            f"(also the best: {_e(r.metric)} {r.best_score:.4f})"
        )
    g = c.overfit_at_recommended
    return (
        f"<div class='reco'><b class='big'>{head}</b><br>{_e(r.reason)}<br>"
        f"<span class='muted'>Overfit gap at the recommended setting: <b>{_e(g.severity)}</b>. "
        f"{_e(g.explanation)}</span>"
        + "".join(f"<br><span class='muted'>Note: {_e(n)}</span>" for n in c.notes)
        + "</div>"
    )


def _dataset_section(res: Demo1BResult, slot: list[int], idx: int) -> str:
    ds, sp = res.state.dataset, res.state.dataset.split
    assert sp is not None
    lb, fin, p = res.leaderboard, res.final, []
    p.append(f"<h1>{idx}. {_e(res.dataset)}</h1>")
    p.append(
        f"<p class='sub'>{_e(res.description)} Target <code>{_e(ds.target)}</code> ({_e(ds.task_type)}); "
        f"split "
        f"{_e(sp.strategy)}: {sp.n_train} train / {sp.n_test} test. Primary metric: <b>{_e(lb.metric)}</b> "
        f"({'higher' if lb.higher_is_better else 'lower'} is better); folds: {_e(lb.scheme)}, "
        f"fingerprint <code>{_e(lb.cv_fingerprint)}</code> (identical for every model). "
        f"Developed on train only; the test split was opened once, at the end.</p>"
    )

    b = res.baseline
    p.append("<h2>Baselines</h2>")
    p.append(
        f"<div class='card'><div class='tool'>baseline &rarr; {_e(b.output_id)}</div>{_e(b.summary)}</div>"
    )

    p.append("<h2>Model comparison</h2>")
    rows = [
        [
            str(r.rank),
            _e(r.family),
            f"<code>{_e(r.ref)}</code>",
            _params(r.params),
            f"{_f(r.mean)} &plusmn; {_f(r.std)}",
            _f(r.train_mean),
            "yes" if r.within_one_se_of_best else "",
            f"{r.fit_seconds:.1f}s",
        ]
        for r in lb.rows
    ]
    p.append(
        _table(
            [
                "#",
                "Model",
                "Ref",
                "Params",
                f"{_e(lb.metric)} (mean &plusmn; std)",
                "Train",
                "Within 1 SE of best",
                "Fit",
            ],
            rows,
        )
    )
    p.append(
        f"<div class='card'><div class='tool'>leaderboard &rarr; "
        f"{_e(lb.output_id)}</div>{_e(lb.summary)}</div>"
    )
    p.append(f"<p>{_e(res.chosen_note)}</p>")
    n_model_charts = 2 if ds.task_type == "binary" else 1
    p.append(
        "<div class='grid'>"
        + "".join(_chart_div(slot, "model") for _ in range(1 + n_model_charts))
        + "</div>"
    )

    p.append("<h2>Tuning diagnostics: how many trees, how deep</h2>")
    p.append(
        "<p class='sub'>LightGBM. Each curve shows train and cross-validation score with &plusmn;1 std "
        "bands. "
        "The star marks the recommendation of the one-standard-error rule: the simplest setting whose "
        "CV score "
        "is within one standard error of the best.</p>"
    )
    for key in ("n_estimators", "max_depth"):
        c = res.curves[key]
        p.append(f"<h3>{_e(key)}</h3>")
        p.append(_reco(c))
        p.append(_chart_div(slot, key))
    lc = res.learning
    p.append("<h3>Learning curve (does more data help?)</h3>")
    p.append(
        f"<div class='reco'>{_e(lc.verdict)}<br><span "
        f"class='muted'>{_e(lc.overfit_at_full_size.explanation)}</span></div>"
    )
    p.append(_chart_div(slot, "learning"))

    o = res.optuna
    p.append("<h2>Optuna (seeded, pruned, CV on train)</h2>")
    p.append(
        f"<div class='card'><div class='tool'>optuna_search &rarr; "
        f"{_e(o.output_id)}</div>{_e(o.summary)}</div>"
    )
    p.append(f"<p class='muted'>{_e(o.note)}</p>")
    p.append(f"<p>Best parameters: {_params(o.best_params)}</p>")
    trial_rows = [
        [str(t.number), _e(t.state), _f(t.value), str(t.folds_scored), _params(t.params)] for t in o.trials
    ]
    p.append(_table(["Trial", "State", "CV score (pruned: partial)", "Folds scored", "Params"], trial_rows))
    n_opt = 2 if any(t == "Optuna parameter importance" for t, _ in res.charts) else 1
    p.append("<div class='grid'>" + "".join(_chart_div(slot, "optuna") for _ in range(n_opt)) + "</div>")

    sg, sl = res.shap, res.shap_local
    p.append("<h2>Explainability (SHAP)</h2>")
    p.append(
        f"<div class='card'><div class='tool'>shap_global &rarr; "
        f"{_e(sg.output_id)}</div>{_e(sg.summary)}</div>"
    )
    p.append(
        _table(
            ["Feature", "mean |SHAP|", "Share"],
            [[_e(f.feature), f"{f.mean_abs_shap:.4g}", f"{f.share:.1%}"] for f in sg.features[:10]],
        )
    )
    p.append("<div class='grid'>" + _chart_div(slot, "shap bar") + _chart_div(slot, "shap swarm") + "</div>")
    p.append(
        f"<div class='card'><div class='tool'>shap_local &rarr; {_e(sl.output_id)}</div>"
        "Out-of-fold explanations (feature names and SHAP values only; no raw rows).</div>"
    )
    lrows = [
        [
            str(e.row_index),
            str(e.fold),
            (
                f"{_e(e.predicted_class)} (p={_f(e.predicted_probability, 3)})"
                if e.predicted_class is not None
                else _f(e.predicted_value)
            ),
            _e(e.actual_class) if e.actual_class is not None else _f(e.actual_value),
            _e("; ".join(f"{c.feature} {c.shap:+.3g}" for c in e.top_contributions[:4])),
        ]
        for e in sl.explanations
    ]
    p.append(_table(["Train row", "Held-out fold", "OOF predicted", "Actual", "Top contributions"], lrows))

    p.append("<h2>Final holdout evaluation (test split opened once)</h2>")
    p.append(
        f"<div class='card'><div class='tool'>final_holdout_evaluation &rarr; "
        f"{_e(fin.output_id)}</div>{_e(fin.summary)}</div>"
    )
    frows = [
        [
            _e(m.metric) + (" <b>(primary)</b>" if m.metric == fin.metric else ""),
            f"{_f(m.cv_mean)} &plusmn; {_f(m.cv_std)}",
            _f(m.test),
        ]
        for m in fin.metrics
    ]
    p.append(_table(["Metric", "CV on train (mean &plusmn; std)", "Held-out test"], frows))
    p.append(f"<p class='muted'>{_e(fin.note)} Model: {_e(fin.family)}, {_params(fin.params)}.</p>")

    p.append("<h2>Runtime</h2>")
    p.append(
        _table(
            ["Step", "Seconds"],
            [[_e(n), f"{s:.1f}"] for n, s in res.timings] + [["<b>total</b>", f"<b>{res.seconds:.1f}</b>"]],
        )
    )
    return "".join(p)


def render_page(results: list[Demo1BResult], title: str = "Phase 1B demo") -> str:
    """One self-contained HTML page (Plotly.js inlined) for one or more dataset results."""
    slot = [0]
    sections = [_dataset_section(r, slot, i + 1) for i, r in enumerate(results)]
    # chart divs are emitted in exactly the order the charts were appended, so chart{i} <-> figure i
    figs = [json.dumps(f).replace("</", "<\\/") for r in results for _, f in r.charts]
    assert slot[0] == len(figs), (slot[0], len(figs))
    script = "".join(
        f"var "
        f"f{i}={fj};Plotly.newPlot('chart{i}',f{i}.data,f{i}.layout,{{responsive:true,displaylogo:false}});"
        for i, fj in enumerate(figs)
    )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{_CSS}{_EXTRA_CSS}</style></head><body><main>"
        f"<p class='sub'>Developer test report. No LLM, no agents: every number is a deterministic tool "
        f"output.</p>"
        + "".join(sections)
        + f"</main><script>{get_plotlyjs()}</script><script>{script}</script></body></html>"
    )
