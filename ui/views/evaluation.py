"""Evaluation page: the scorecard of any eval, with several evals side by side (e.g. phase4 vs phase4b)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from dsagent import service
from ui import components as C
from ui.components import esc, fmt


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(nd: int):
    return lambda x: "n/a" if x is None else fmt(x, nd)


def _plain(x: Any) -> str:
    return "n/a" if x is None else str(x)


# (label, getter(profile_numbers) -> display string, hint)
METRICS: list[tuple[str, Any, str]] = [
    (
        "Runs completed",
        lambda p: f"{p.get('n_completed')}/{p.get('n_runs')}",
        "runs that finished without crashing",
    ),
    (
        "Planted problems detected",
        lambda p: f"{p.get('problems_detected')}/{p.get('problems_planted')}",
        "a finding names the problem at the right severity",
    ),
    ("Leaky columns excluded", lambda p: _pct(p.get("leaks_excluded_rate")), "must be 100%: the leak guard"),
    ("Wrongly excluded columns", lambda p: _plain(p.get("wrong_exclusions")), "legitimate features removed"),
    (
        "Critical false alarms (clean control)",
        lambda p: _plain(p.get("critical_false_alarms_on_clean")),
        "must be 0",
    ),
    (
        "Decision accuracy",
        lambda p: _pct(p.get("decision_accuracy")),
        "exclude/keep decisions that match the ground truth",
    ),
    ("Numbers verified", lambda p: _pct(p.get("verify_pass_rate")), "every number traces to a tool output"),
    ("Critic sign-off", lambda p: _pct(p.get("signoff_rate")), "runs the Critic approved"),
    ("Held-out within 2 SD of CV", lambda p: _pct(p.get("within_noise_rate")), "the honest-estimate check"),
    (
        "Same exclusions across repeats",
        lambda p: _pct((p.get("consistency") or {}).get("same_exclusions")),
        "consistency",
    ),
    (
        "Exclusion overlap (Jaccard)",
        lambda p: _num(3)((p.get("consistency") or {}).get("exclusion_jaccard")),
        "1.0 = identical sets",
    ),
    (
        "Same model family across repeats",
        lambda p: _pct((p.get("consistency") or {}).get("same_family")),
        "consistency",
    ),
    ("Tool error rate", lambda p: _pct(p.get("tool_error_rate")), "failed tool calls (agents retry)"),
    ("Cost per run", lambda p: C.fmt_cost(p.get("cost_usd_per_run")), "LLM spend"),
    ("Time per run", lambda p: C.fmt_secs(p.get("seconds_per_run")), "wall clock"),
]


def _headline_cards(evals: dict[str, dict[str, Any]], profile: str) -> None:
    cols = st.columns(len(evals), gap="large")
    for col, (eid, sc) in zip(cols, evals.items(), strict=True):
        lines = (sc.get("headline") or {}).get("lines", [])
        with col:
            body = "".join(f"<li style='margin-bottom:.3rem'>{esc(x)}</li>" for x in lines)
            st.markdown(
                f"<div class='dsa-card'><div style='font-weight:700;font-size:1.05rem'>{esc(eid)}</div>"
                f"<div class='dsa-muted'>{esc(sc.get('n_runs'))} runs · {esc(C.fmt_cost(sc.get('total_cost_usd')))} spent · "
                f"headline for {esc((sc.get('headline') or {}).get('profile'))}</div><ul style='padding-left:1.1rem;margin:.6rem 0 0 0'>{body}</ul></div>",
                unsafe_allow_html=True,
            )


def _metric_table(evals: dict[str, dict[str, Any]], profile: str) -> None:
    rows = []
    for label, get, hint in METRICS:
        cells = []
        for sc in evals.values():
            p = (sc.get("profiles") or {}).get(profile)
            cells.append(esc(get(p)) if p else '<span class="dsa-muted">no runs</span>')
        rows.append([f"<b>{esc(label)}</b><div class='dsa-muted'>{esc(hint)}</div>", *cells])
    st.markdown(
        C.html_table(["Metric", *evals.keys()], rows, widths=["34%", *[f"{66 // len(evals)}%"] * len(evals)]),
        unsafe_allow_html=True,
    )


def _detection(evals: dict[str, dict[str, Any]], profile: str) -> None:
    problems: list[str] = []
    for sc in evals.values():
        for p in (sc.get("detection_matrix") or {}).get("problems", []):
            if p not in problems:
                problems.append(p)
    if not problems:
        st.caption("No detection data.")
        return
    z, text = [], []
    for p in problems:
        zr, tr = [], []
        for sc in evals.values():
            cell = ((sc.get("detection_matrix") or {}).get("cells", {}).get(p, {}) or {}).get(profile)
            if cell and cell.get("n"):
                zr.append(cell["detected"] / cell["n"])
                tr.append(f"{cell['detected']}/{cell['n']}")
            else:
                zr.append(None)
                tr.append("–")
        z.append(zr)
        text.append(tr)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(evals.keys()),
            y=problems,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, C.VERM], [0.5, C.ORANGE], [1.0, C.GREEN]],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=3,
            ygap=3,
            hoverongaps=False,
        )
    )
    C.base_layout(
        fig, f"Planted problem × eval (detected / runs), profile {profile}", 80 + 34 * len(problems)
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top", type="category")
    fig.update_layout(margin={"l": 230, "r": 20, "t": 90, "b": 20})
    st.plotly_chart(fig, width="stretch", theme=None, key="eval-detect", config={"displayModeBar": False})
    st.caption("Green: every run found the problem. Grey cell: that eval did not include the dataset.")


def _naive(evals: dict[str, dict[str, Any]], profile: str) -> None:
    cols = st.columns(len(evals), gap="large")
    for col, (eid, sc) in zip(cols, evals.items(), strict=True):
        rows = [r for r in sc.get("naive_comparison", []) if r.get("profile") == profile]
        with col:
            st.markdown(f"**{esc(eid)}**")
            if not rows:
                st.caption("No comparison for this profile.")
                continue
            body = []
            for r in rows:
                leaky = r.get("leaky")
                body.append(
                    [
                        esc(r["dataset"]) + (" " + C.badge("leaky", "#FFFFFF", C.VERM) if leaky else ""),
                        f'<span style="white-space:nowrap">{esc(r["metric"])}</span>',
                        esc(fmt(r.get("ours_test"), 3)),
                        esc(fmt(r.get("naive_test"), 3)),
                        esc(fmt(r.get("cv_inflation"), 3)),
                    ]
                )
            st.markdown(
                C.html_table(
                    [
                        "Dataset",
                        "Metric",
                        "Ours held-out",
                        "Naive held-out",
                        "Naive CV looks better by",
                    ],
                    body,
                    widths=["30%", "16%", "17%", "17%", "20%"],
                ),
                unsafe_allow_html=True,
            )
    st.caption(
        "Naive AutoML = a default LightGBM on all columns, scored on the same split. On leaky data its CV is inflated by the leak "
        "(it looks better than our honest pipeline, positive value in the last column); on clean data our held-out score should match or beat it."
    )


def render() -> None:
    C.inject_css()
    st.markdown("## Evaluation")
    listed = [e for e in service.list_evals() if e.has_scorecard]
    if not listed:
        C.empty_state(
            "No scorecards yet",
            "Run `scripts/run_evals.py` to evaluate the agents on the benchmark datasets.",
        )
        return
    ids = [e.eval_id for e in listed]
    default = [i for i in ("phase4", "phase4b") if i in ids] or ids[-2:]
    pick = st.multiselect(
        "Evals to show (side by side)", ids, default=default, max_selections=3, key="eval-pick"
    )
    if not pick:
        st.info("Pick at least one eval.")
        return
    evals = {i: service.load_eval(i) for i in pick}
    profiles = sorted(
        {p for sc in evals.values() for p in (sc.get("profiles") or {})}, key=lambda p: (p != "claude_dev", p)
    )
    profile = st.selectbox(
        "Profile", profiles, index=0, key="eval-profile", help="The scorecard is computed per LLM profile."
    )

    st.markdown("### Headline numbers")
    _headline_cards(evals, profile)
    st.markdown(f"### Metrics side by side · {esc(profile)}")
    _metric_table(evals, profile)
    st.markdown("### Detection matrix")
    _detection(evals, profile)
    st.markdown("### Naive AutoML comparison")
    _naive(evals, profile)
    st.markdown("### Failures and problems")
    cols = st.columns(len(evals), gap="large")
    for col, (eid, sc) in zip(cols, evals.items(), strict=True):
        with col:
            st.markdown(f"**{esc(eid)}**")
            fails = [f for f in sc.get("failures", []) if f.get("profile") == profile]
            if not fails:
                C.callout("ok", "No flagged problems for this profile.")
            for f in fails:
                C.callout("warn", f"<b>{esc(f.get('key'))}</b><br>{esc('; '.join(f.get('problems', [])))}")
