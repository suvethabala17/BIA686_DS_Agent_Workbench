"""The results tabs of one run. Each ``tab_*`` function takes the ``RunResults`` from ``service.load_results`` and
only displays it."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from dsagent import service
from ui import components as C
from ui.components import esc, fmt, plain


def _findings(res: service.RunResults, **where: str) -> list[service.FindingView]:
    out = [f for f in res.findings if all(getattr(f, k) == v for k, v in where.items())]
    return sorted(out, key=lambda f: C.SEVERITY_ORDER.get(f.severity, 9))


def _finding_card(f: service.FindingView, key: str) -> None:
    sev = f.severity
    cls = "crit" if sev == "critical" else "high" if sev == "high" else ""
    cols_html = C.chips(f.columns) if f.columns else ""
    st.markdown(
        f'<div class="dsa-card {cls}"><div>{C.severity_badge(sev)}<span class="dsa-title">{esc(f.title)}</span></div>'
        f'<div style="margin:.4rem 0 .3rem 0">{esc(f.detail)}</div>'
        f'<div>{cols_html}<span class="dsa-muted"> reported by {esc(f.agent_label)}</span></div></div>',
        unsafe_allow_html=True,
    )
    if f.evidence:
        with st.expander(f"Evidence ({len(f.evidence)})"):
            rows = [
                [esc(e.tool), f"<code>{esc(e.output_id)}.{esc(e.field)}</code>", esc(e.value or "")]
                for e in f.evidence
            ]
            st.markdown(
                C.html_table(["Tool", "Source", "Value"], rows, widths=["22%", "38%", "40%"]),
                unsafe_allow_html=True,
            )


def _agent_findings(
    res: service.RunResults,
    agent: str,
    key: str,
    title: str = "What the agent concluded",
    category: str | None = None,
) -> None:
    items = _findings(res, agent=agent, **({"category": category} if category else {}))
    if not items:
        return
    st.markdown(f"#### {title}")
    for f in items:
        _finding_card(f, f"{key}-{f.id}")


# ======================================================================================================
# Overview
# ======================================================================================================
def tab_overview(res: service.RunResults) -> None:
    h, d = res.headline, res.dataset
    metric = C.metric_label(h.get("metric"))
    task = d.get("task_type") or "unknown task"
    st.markdown(
        f'<div class="dsa-muted">{esc(d.get("filename"))} · {fmt(d.get("rows"))} rows × {fmt(d.get("cols"))} columns'
        f" · target <b>{esc(d.get('target') or 'not chosen')}</b> ({esc(task)}) · "
        f"train {fmt(d.get('n_train'))} / held-out {fmt(d.get('n_test'))} rows</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"**Goal:** {plain(res.goal)}")
    if d.get("sampled"):
        st.caption(
            f"The dataset was sampled from {fmt(d.get('rows_original'))} rows to stay within the local row limit."
        )

    signoff = h.get("critic_signoff")
    cards = [
        C.kpi(
            "Selected model",
            str(h.get("selected_model") or "none yet"),
            f"{metric}, "
            + (
                "higher is better"
                if h.get("higher_is_better")
                else "lower is better"
                if h.get("higher_is_better") is False
                else ""
            ),
        ),
        C.kpi(
            f"CV {metric}",
            fmt(h.get("cv_mean")),
            f"± {fmt(h.get('cv_std'))} over folds (train only)"
            if h.get("cv_std") is not None
            else "train split only",
        ),
        C.kpi(
            f"Held-out {metric}",
            fmt(h.get("test_score")) if h.get("final_evaluated") else "not run",
            (
                f"{'within' if h.get('within_cv_noise') else 'outside'} CV noise · {fmt(h.get('n_test'))} rows"
                if h.get("final_evaluated")
                else "needs the Critic's sign-off"
            ),
        ),
        C.kpi("Baseline (dummy)", fmt(h.get("baseline")), f"{metric}, CV on train"),
        C.kpi(
            "Critic sign-off",
            "Signed off" if signoff else "Not signed off",
            "all critical checks passed" if signoff else "final evaluation blocked or not reached",
            color=C.GREEN if signoff else C.VERM,
        ),
        C.kpi(
            "Columns excluded",
            fmt(h.get("n_excluded")),
            f"{len(res.policy_excluded)} by policy"
            + (f", {len(res.overridden)} overridden" if res.overridden else ""),
        ),
    ]
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards, strict=True):
        col.markdown(card, unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Executive summary")
        if res.executive_summary:
            st.markdown(plain(res.executive_summary))
            if res.limitations:
                st.markdown(f"**Limitations.** {plain(res.limitations)}")
            if res.next_steps:
                st.markdown("**Suggested next steps**")
                for s in res.next_steps:
                    st.markdown(f"- {plain(s)}")
        else:
            st.info(
                "No report was written for this run"
                + (f": {h.get('stop_reason')}" if h.get("stop_reason") else ".")
                + " The other tabs show what was completed."
            )
    with right:
        st.markdown("#### Needs your attention")
        shown = False
        if h.get("stop_reason") and not res.executive_summary:
            C.callout("crit", f"<b>Run stopped early.</b> {esc(h['stop_reason'])}")
            shown = True
        for col in res.overridden:
            why = next((x.rationale for x in res.decisions if x.kind == "override" and x.column == col), "")
            C.callout(
                "crit",
                f"<b>Override.</b> The Principal kept <code>{esc(col)}</code>, a column that tools flagged for "
                f"exclusion. Reason given: {esc(why)}",
            )
            shown = True
        crit = [f for f in res.findings if f.severity == "critical" and f.agent == "data_auditor"]
        for f in crit:
            C.callout("crit", f"<b>Critical: {esc(f.title)}</b><br>{esc(f.detail)}<br>{C.chips(f.columns)}")
            shown = True
        pol = [x for x in res.decisions if x.kind == "policy"]
        if pol:
            lines = "".join(
                f"<div style='margin-top:.35rem'><code>{esc(x.column)}</code> <span class='dsa-muted'>— {esc(x.rationale)}</span></div>"
                for x in pol
            )
            C.callout(
                "policy",
                f"<b>Excluded automatically by policy</b> ({len(pol)}). These columns were removed before feature "
                f"engineering because a tool flagged them, not because an LLM said so.{lines}",
            )
            shown = True
        for w in res.warnings:
            C.callout("warn", f"<b>{esc(w['code'])}</b> {esc(w['message'])}")
            shown = True
        if not shown:
            C.callout(
                "ok",
                "<b>No critical issues.</b> No column needed policy exclusion and the run raised no warnings.",
            )


# ======================================================================================================
# Data quality
# ======================================================================================================
def _decisions_table(res: service.RunResults) -> None:
    if not res.decisions:
        st.caption("No decisions were recorded.")
        return
    rows = []
    sel = set()
    for i, x in enumerate(res.decisions):
        action = {
            "exclude_column": "Exclude",
            "keep_column": "Keep",
            "override_keep": "Keep (override)",
            "note": "Note",
        }.get(x.action, x.action)
        status = x.status.replace("_", " ")
        rows.append(
            [
                esc(x.id),
                C.kind_badge(x.kind),
                esc(action),
                f"<code>{esc(x.column)}</code>" if x.column else "",
                esc(status),
                esc(x.rationale),
            ]
        )
        if x.kind == "override":
            sel.add(i)
    st.markdown(
        C.html_table(
            ["Id", "Decided by", "Action", "Column", "Status", "Why"],
            rows,
            widths=["5%", "11%", "11%", "16%", "9%", "48%"],
            selected=sel,
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "POLICY: code excluded the column from tool evidence (measured leakage, identifiers, constants). "
        "PRINCIPAL: the supervisor agent decided. OVERRIDE: the Principal kept a policy-excluded column; it is highlighted."
    )


def tab_data_quality(res: service.RunResults) -> None:
    items = _findings(res, agent="data_auditor")
    st.markdown("#### Findings")
    if not items:
        st.info("The Data Auditor has not reported findings for this run.")
    counts: dict[str, int] = {}
    for f in items:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    if counts:
        st.markdown(
            " ".join(
                f"{C.severity_badge(s)} <span class='dsa-muted'>{n}</span>&nbsp;&nbsp;"
                for s, n in sorted(counts.items(), key=lambda kv: C.SEVERITY_ORDER[kv[0]])
            ),
            unsafe_allow_html=True,
        )
    for f in items:
        _finding_card(f, f"dq-{f.id}")
    st.markdown("#### Decisions")
    _decisions_table(res)
    if res.excluded_columns:
        st.markdown("**Excluded from modeling:** " + C.chips(res.excluded_columns), unsafe_allow_html=True)


# ======================================================================================================
# Features
# ======================================================================================================
def tab_features(res: service.RunResults) -> None:
    f = res.features
    metric = C.metric_label(f.get("metric"))
    cands = f.get("candidates") or []
    if not cands:
        st.info("No feature sets were evaluated in this run.")
        _agent_findings(res, "feature_engineer", "fe")
        return
    st.markdown(
        "Every candidate feature set is scored by cross-validation on the **training split** and compared with the plain "
        "baseline spec (defaults plus the excluded columns). A candidate is kept only if its gain is larger than one "
        "standard error."
    )
    base = f.get("baseline_mean")
    if f.get("kept_baseline"):
        C.callout(
            "ok",
            "<b>Result: the plain baseline feature set was kept.</b> No engineered candidate beat it by more than one standard error.",
        )
    else:
        kept = next((c for c in cands if c["kept"] and c["baseline_mean"] is not None), None)
        if kept:
            C.callout(
                "ok", f"<b>Result: an engineered feature set was kept</b> — {esc(kept['description'])}."
            )
    rows = [
        [
            "<b>Baseline</b>",
            "plain defaults + exclusions",
            esc(fmt(base)),
            "",
            "",
            C.badge("reference", C.INK, "#DDE3EA"),
            "Every candidate is compared with this score.",
        ]
    ]
    for c in cands:
        if c["baseline_mean"] is None:
            continue  # the baseline spec itself
        badge = C.badge("KEEP", "#FFFFFF", C.GREEN) if c["kept"] else C.badge("REJECT", C.INK, "#DDE3EA")
        rows.append(
            [
                esc(c["spec_id"]),
                esc(c["description"]),
                f"{esc(fmt(c['cv_mean']))} ± {esc(fmt(c['cv_std']))}",
                esc(fmt(c["gain"])),
                esc(fmt(c["se"])),
                badge,
                esc(c["verdict"]),
            ]
        )
    st.markdown(
        C.html_table(
            [
                "Spec",
                "What it does",
                f"CV {metric}",
                "Gain vs baseline",
                "1 SE",
                "Decision",
                "Why (from the tool)",
            ],
            rows,
            widths=["9%", "20%", "13%", "9%", "7%", "9%", "33%"],
        ),
        unsafe_allow_html=True,
    )
    plotted = [c for c in cands if c["baseline_mean"] is not None]
    if plotted:
        names = ["baseline"] + [c["spec_id"] for c in plotted]
        means = [base] + [c["cv_mean"] for c in plotted]
        stds = [None] + [c["cv_std"] for c in plotted]
        colors = [C.MUTED] + [C.GREEN if c["kept"] else C.BLUE for c in plotted]
        fig = go.Figure(
            go.Bar(
                x=names,
                y=means,
                marker_color=colors,
                error_y={"type": "data", "array": [s or 0 for s in stds], "color": C.INK},
            )
        )
        C.base_layout(fig, f"Candidate feature sets vs baseline (CV {metric}, mean ± std; axis zoomed)", 320)
        lows = [m - (s or 0) for m, s in zip(means, stds, strict=True) if m is not None]
        highs = [m + (s or 0) for m, s in zip(means, stds, strict=True) if m is not None]
        pad = (max(highs) - min(lows)) * 0.5 or 0.01
        fig.update_yaxes(range=[min(lows) - pad, max(highs) + pad])
        st.plotly_chart(fig, width="stretch", theme=None, key="fe-bar", config={"displaylogo": False})
    _agent_findings(res, "feature_engineer", "fe")


# ======================================================================================================
# Models
# ======================================================================================================
def tab_models(res: service.RunResults) -> None:
    m = res.models
    if not m.get("rows"):
        st.info("No models were compared in this run.")
        return
    metric = C.metric_label(m.get("metric"))
    st.markdown(f"**Selected: {esc(m['selected_family'])}.** {plain(m.get('selection_reason') or '')}")
    rows = []
    sel = set()
    for i, r in enumerate(m["rows"]):
        if r["family"] == m["selected_family"] and r["mean"] == next(
            (x["mean"] for x in m["rows"] if x["family"] == m["selected_family"]), None
        ):
            sel.add(i)
        rows.append(
            [
                esc(r["rank"]),
                f"<b>{esc(r['family'])}</b>"
                + (" " + C.badge("selected", "#FFFFFF", C.GREEN) if i in sel else ""),
                esc(fmt(r["mean"])),
                esc(fmt(r["std"])),
                esc(fmt(r.get("train_mean"))),
                "yes" if r.get("within_one_se_of_best") else "no",
                esc(fmt(r.get("fit_seconds"), 2)),
                esc(r.get("n_features_out") if r.get("n_features_out") is not None else ""),
            ]
        )
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            C.html_table(
                [
                    "#",
                    "Model",
                    f"CV {metric}",
                    "Std",
                    "Train score",
                    "Within 1 SE of best",
                    "Fit s",
                    "Features",
                ],
                rows,
                widths=["4%", "22%", "12%", "11%", "12%", "14%", "8%", "9%"],
                selected=sel,
            ),
            unsafe_allow_html=True,
        )
        o = m.get("overfit")
        if o:
            sev = o.get("severity", "none")
            st.markdown(
                f"**Overfitting check** {C.severity_badge({'none': 'info', 'mild': 'low', 'moderate': 'medium'}.get(sev, 'high'))} "
                f"&nbsp;{esc(o.get('explanation'))}",
                unsafe_allow_html=True,
            )
    with right:
        C.show_figure(m.get("bar_figure"), key="lb-bar")
    st.markdown("#### Diagnostics of the selected model (out-of-fold predictions, training split)")
    diag = m.get("diagnostics") or {}
    if not diag:
        st.caption(
            "Diagnostic charts were not produced for this run (runs made before they were added do not have them)."
        )
    else:
        names = [k for k in ("confusion_matrix_cv", "roc_curve", "residuals_cv") if k in diag]
        cols = st.columns(len(names))
        for col, name in zip(cols, names, strict=True):
            with col:
                C.show_figure(diag[name]["figure"], key=f"diag-{name}")
                st.caption(diag[name].get("summary") or "")
    _agent_findings(res, "model_builder", "mb", "What the Model Builder concluded", "model")


# ======================================================================================================
# Tuning
# ======================================================================================================
def tab_tuning(res: service.RunResults) -> None:
    t = res.tuning
    if not t.get("curves") and not t.get("optuna"):
        st.info("No tuning evidence exists for this run.")
        return
    st.markdown("#### How many trees / how deep: validation curves")
    st.caption(
        "The star marks the recommended value: the simplest setting within one standard error of the best CV score."
    )
    curves = t.get("curves") or []
    for i in range(0, len(curves), 2):
        cols = st.columns(2, gap="large")
        for col, c in zip(cols, curves[i : i + 2], strict=False):
            with col:
                C.show_figure(c["figure"], key=f"vc-{c['output_id']}")
                same = c["recommended_value"] == c["best_value"]
                st.markdown(
                    f"**Recommendation:** use `{esc(c['param'])} = {esc(c['recommended_value'])}`"
                    + (
                        ""
                        if same
                        else f" (the best score was at {esc(c['best_value'])}, but this is simpler and statistically as good)"
                    )
                    + f". {plain(c.get('reason') or '')}"
                )
                if c.get("overfit"):
                    st.caption(c["overfit"])
    lc = t.get("learning_curve")
    st.markdown("#### Would more data help? Learning curve")
    if lc:
        left, right = st.columns([3, 2], gap="large")
        with left:
            C.show_figure(lc["figure"], key="lc")
        with right:
            C.callout("policy" if lc.get("still_improving") else "ok", esc(lc.get("verdict")))
    else:
        st.caption(
            "No learning curve for this run (runs made before diagnostics were added do not have one)."
        )
    st.markdown("#### Optuna search")
    o = t.get("optuna")
    if not o:
        st.caption("No Optuna search was run.")
    else:
        st.markdown(plain(o.get("summary") or ""))
        if o.get("note"):
            st.caption(o["note"])
        left, right = st.columns(2, gap="large")
        with left:
            C.show_figure(
                o.get("history_figure"),
                key="op-hist",
                empty="Optimization-history chart not available for this run.",
            )
        with right:
            C.show_figure(
                o.get("importance_figure"),
                key="op-imp",
                empty="Parameter-importance chart not available for this run.",
            )
        with st.expander("Best parameters and all trials"):
            bp = o.get("best_params") or {}
            st.markdown("**Best parameters:** " + ", ".join(f"`{esc(k)}={esc(v)}`" for k, v in bp.items()))
            rows = [
                [
                    esc(r["number"]),
                    esc(r["state"]),
                    esc(fmt(r.get("value"))),
                    esc(r.get("folds_scored")),
                    esc(", ".join(f"{k}={v}" for k, v in (r.get("params") or {}).items())),
                ]
                for r in o.get("trials", [])
            ]
            st.markdown(
                C.html_table(["Trial", "State", "CV score", "Folds scored", "Parameters"], rows),
                unsafe_allow_html=True,
            )
    _agent_findings(res, "model_builder", "tune", "What the Model Builder concluded about tuning", "tuning")


# ======================================================================================================
# Explain
# ======================================================================================================
def tab_explain(res: service.RunResults) -> None:
    x = res.explain
    if not x.get("features"):
        st.info("No explanation exists for this run.")
        return
    st.markdown(plain(x.get("summary") or ""))
    left, right = st.columns(2, gap="large")
    with left:
        C.show_figure(x.get("bar_figure"), key="shap-bar")
    with right:
        C.show_figure(x.get("beeswarm_figure"), key="shap-bee")
    with st.expander("All feature importances (mean |SHAP|)"):
        rows = [
            [esc(f["feature"]), esc(fmt(f["mean_abs_shap"])), esc(f"{f['share']:.1%}")] for f in x["features"]
        ]
        st.markdown(
            C.html_table(
                ["Feature", "Mean |SHAP|", "Share of total importance"], rows, widths=["50%", "25%", "25%"]
            ),
            unsafe_allow_html=True,
        )
    st.markdown("#### Individual predictions in plain language")
    st.caption(
        "Out-of-fold training rows: each was predicted by a model that never saw it. The held-out test split is not used here."
    )
    for i, ex in enumerate(x.get("local") or []):
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown(
                f'<div class="dsa-card"><b>Row {esc(ex["row_index"])}</b><br>{esc(ex["sentence"])}</div>',
                unsafe_allow_html=True,
            )
        with right:
            contrib = sorted(ex["contributions"], key=lambda c: c["shap"])
            fig = go.Figure(
                go.Bar(
                    x=[c["shap"] for c in contrib],
                    y=[c["feature"] for c in contrib],
                    orientation="h",
                    marker_color=[C.VERM if c["shap"] > 0 else C.BLUE for c in contrib],
                )
            )
            C.base_layout(fig, "", 230)
            fig.update_layout(
                margin={"l": 10, "r": 10, "t": 10, "b": 30}, xaxis_title="push on the prediction (SHAP)"
            )
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                key=f"shap-local-{i}",
                config={"displayModeBar": False},
            )
    _agent_findings(res, "explainer", "ex", "What the Explainer concluded")


# ======================================================================================================
# Critic
# ======================================================================================================
def tab_critic(res: service.RunResults) -> None:
    c = res.critic
    if not c["checklists"]:
        st.info("The Critic has not reviewed this run.")
        return
    if c["signoff"]:
        C.callout(
            "ok",
            "<b>Signed off.</b> No critical check failed, so the held-out evaluation was allowed to run (once).",
        )
    elif c["blocked"]:
        C.callout(
            "crit",
            "<b>Blocked.</b> A critical check failed, so the final evaluation never ran and the held-out split stayed sealed.",
        )
    else:
        C.callout("warn", "<b>Not signed off.</b> The run ended before the Critic's verdict was applied.")
    for r in c["reopens"]:
        st.markdown(f"↩ The Critic sent the **{esc(r['step'])}** step back: {plain(r['reason'])}")
    for cl in c["checklists"]:
        n_fail = sum(1 for k in cl["checks"] if not k["passed"])
        label = f"{cl['label']}: " + ("all checks passed" if not n_fail else f"{n_fail} failed")
        with st.expander(label, expanded=bool(n_fail)):
            rows = [
                [
                    C.pass_badge(k["passed"], k["critical"]),
                    esc(k["title"]),
                    esc("critical" if k["critical"] else "advisory"),
                    esc(k["detail"]),
                ]
                for k in cl["checks"]
            ]
            st.markdown(
                C.html_table(
                    ["Result", "Check", "Weight", "Detail"], rows, widths=["9%", "30%", "9%", "52%"]
                ),
                unsafe_allow_html=True,
            )
    _agent_findings(res, "critic", "cr", "The Critic's written review")


# ======================================================================================================
# Report and logs
# ======================================================================================================
def tab_report_logs(res: service.RunResults, run_key: str) -> None:
    st.markdown("#### Downloads")
    cols = st.columns(4)
    specs = [
        ("report.md", "Report (Markdown)", "text/markdown"),
        ("report.html", "Report (HTML, charts included)", "text/html"),
        ("state.json", "Run state (JSON)", "application/json"),
        ("trace.jsonl", "Trace (JSONL)", "application/jsonl"),
    ]
    for col, (name, label, mime) in zip(cols, specs, strict=True):
        data = service.read_run_file(run_key, name)
        if data is None:
            col.button(
                label,
                disabled=True,
                key=f"dl-{name}-na",
                help="Not produced for this run.",
                width="stretch",
            )
        else:
            col.download_button(
                label,
                data,
                file_name=f"{res.run_id.split('/')[-1]}-{name}",
                mime=mime,
                key=f"dl-{name}",
                width="stretch",
            )
    md = service.read_run_file(run_key, "report.md")
    if md:
        with st.expander("Preview report.md"):
            st.markdown(md.decode("utf-8", errors="replace"))

    lg = res.logs
    st.markdown("#### Tokens and cost per agent")
    t = lg["totals"]
    if t.get("requests"):
        a, b, c_, d = st.columns(4)
        a.markdown(
            C.kpi("LLM requests", fmt(t["requests"]), f"{fmt(t.get('cache_hits') or 0)} cache hits"),
            unsafe_allow_html=True,
        )
        b.markdown(
            C.kpi(
                "Tokens",
                fmt((t.get("prompt_tokens") or 0) + (t.get("completion_tokens") or 0)),
                f"{fmt(t.get('prompt_tokens'))} in / {fmt(t.get('completion_tokens'))} out",
            ),
            unsafe_allow_html=True,
        )
        c_.markdown(
            C.kpi("Cost", C.fmt_cost(t.get("cost_usd")), "LLM provider prices"), unsafe_allow_html=True
        )
        d.markdown(
            C.kpi(
                "Retries / fallbacks",
                f"{t.get('retries') or 0} / {t.get('fallbacks') or 0}",
                "provider resilience",
            ),
            unsafe_allow_html=True,
        )
        left, right = st.columns([3, 2], gap="large")
        with left:
            rows = [
                [esc(r["agent"]), esc(r["requests"]), esc(fmt(r["tokens"])), esc(C.fmt_cost(r["cost_usd"]))]
                for r in lg["per_agent"]
            ]
            st.markdown(C.html_table(["Agent", "Requests", "Tokens", "Cost"], rows), unsafe_allow_html=True)
        with right:
            if lg["per_agent"]:
                fig = go.Figure(
                    go.Bar(
                        x=[r["agent"] for r in lg["per_agent"]],
                        y=[r["tokens"] for r in lg["per_agent"]],
                        marker_color=C.BLUE,
                    )
                )
                C.base_layout(fig, "Tokens per agent", 260)
                st.plotly_chart(
                    fig,
                    width="stretch",
                    theme=None,
                    key="tok-agent",
                    config={"displayModeBar": False},
                )
    else:
        st.caption("No LLM usage was recorded for this run.")

    st.markdown("#### Tool calls")
    errs = sum(1 for r in lg["tool_calls"] if not r["ok"])
    st.caption(
        f"{len(lg['tool_calls'])} calls, {errs} with an error. Every number in the results comes from one of these."
    )
    rows = [
        [
            esc(r["n"]),
            esc(r["agent"]),
            f"<code>{esc(r['tool'])}</code>",
            "✓" if r["ok"] else "✕ " + esc((r.get("error") or "")[:120]),
            esc(fmt(r["seconds"], 2)),
        ]
        for r in lg["tool_calls"]
    ]
    with st.expander(f"Tool-call table ({len(rows)})", expanded=False):
        st.markdown(
            C.html_table(
                ["#", "Agent", "Tool", "Result", "Seconds"], rows, widths=["6%", "20%", "28%", "38%", "8%"]
            ),
            unsafe_allow_html=True,
        )

    st.markdown("#### Trace")
    kinds = sorted({e["type"] for e in lg["events"]})
    pick = st.multiselect(
        "Event types",
        kinds,
        default=[k for k in ("node", "policy", "turn", "submit") if k in kinds],
        key=f"trace-kinds-{res.run_id}",
    )
    shown = [e for e in lg["events"] if e["type"] in pick]
    rows = []
    for e in shown:
        what = e.get("tool") or e.get("node") or e.get("event") or e.get("step") or ""
        extra = ""
        if e["type"] == "llm":
            extra = f"{fmt(e.get('tokens_in') or 0)} in / {fmt(e.get('tokens_out') or 0)} out · {C.fmt_cost(e.get('cost_usd'))}"
        elif e["type"] == "policy":
            extra = "excluded: " + ", ".join(e.get("columns") or [])
        elif e.get("stop_reason"):
            extra = str(e["stop_reason"])
        rows.append(
            [
                esc(e.get("seq")),
                esc(str(e.get("ts", ""))[11:19]),
                esc(e["type"]),
                esc(e.get("agent", "")),
                esc(what),
                esc("" if e.get("seconds") is None else fmt(e["seconds"], 2)),
                esc(extra),
            ]
        )
    st.markdown(
        C.html_table(
            ["#", "Time", "Type", "Agent", "What", "Seconds", "Detail"],
            rows,
            widths=["5%", "9%", "9%", "14%", "20%", "8%", "35%"],
        ),
        unsafe_allow_html=True,
    )


TABS = ["Overview", "Data Quality", "Features", "Models", "Tuning", "Explain", "Critic", "Report & Logs"]


def render_results(run_key: str, res: service.RunResults) -> None:
    tabs = st.tabs(TABS)
    with tabs[0]:
        tab_overview(res)
    with tabs[1]:
        tab_data_quality(res)
    with tabs[2]:
        tab_features(res)
    with tabs[3]:
        tab_models(res)
    with tabs[4]:
        tab_tuning(res)
    with tabs[5]:
        tab_explain(res)
    with tabs[6]:
        tab_critic(res)
    with tabs[7]:
        tab_report_logs(res, run_key)
