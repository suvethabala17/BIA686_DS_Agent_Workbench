"""Past runs: every run under runs/ and evals/results/*/runs/, reopenable."""

from __future__ import annotations

import streamlit as st

from dsagent import service
from ui import components as C
from ui import nav
from ui.components import esc

STATE_COLOR = {
    "finished": (C.GREEN, "#FFFFFF"),
    "running": (C.BLUE, "#FFFFFF"),
    "failed": (C.VERM, "#FFFFFF"),
}


def render() -> None:
    C.inject_css()
    st.markdown("## Past runs")
    runs = service.list_runs()
    if not runs:
        C.empty_state(
            "No runs yet", "Runs you start appear here, together with the runs of every evaluation."
        )
        return
    c1, c2, c3 = st.columns([2, 2, 3])
    sources = sorted({r.source for r in runs}, key=lambda s: (s != "runs", s))
    src = c1.multiselect("Where from", sources, default=sources, key="pr-src")
    states = sorted({r.state for r in runs})
    stt = c2.multiselect("Status", states, default=states, key="pr-state")
    text = c3.text_input("Search goal or dataset", key="pr-text").strip().lower()
    rows = [
        r
        for r in runs
        if r.source in src
        and r.state in stt
        and (not text or text in (r.goal + " " + r.dataset + " " + r.run_id).lower())
    ]
    st.caption(f"{len(rows)} of {len(runs)} runs")
    table = []
    for r in rows[:300]:
        bg, fg = STATE_COLOR.get(r.state, ("#DDE3EA", C.INK))
        table.append(
            [
                esc(r.created),
                esc("this app" if r.source == "runs" else r.source.replace("eval:", "eval ")),
                f"<code>{esc(r.run_id)}</code>",
                esc(r.dataset),
                esc(r.goal[:110]),
                C.badge(r.state, fg, bg),
                "✓" if r.signed_off else "–",
                esc(C.fmt_cost(r.cost_usd) if r.cost_usd is not None else ""),
            ]
        )
    st.markdown(
        C.html_table(
            ["Started (UTC)", "Source", "Run", "Dataset", "Goal", "Status", "Sign-off", "Cost"],
            table,
            widths=["12%", "9%", "20%", "12%", "27%", "8%", "6%", "6%"],
        ),
        unsafe_allow_html=True,
    )
    if len(rows) > 300:
        st.caption("Showing the first 300; narrow the filters to see others.")
    st.write("")
    keys = [r.run_key for r in rows]
    if keys:
        a, b = st.columns([4, 1], vertical_alignment="bottom")
        pick = a.selectbox(
            "Open a run",
            keys,
            format_func=lambda k: next(
                f"{r.created} · {r.dataset} · {r.run_id} ({r.source.replace('eval:', 'eval ')})"
                for r in rows
                if r.run_key == k
            ),
            key="pr-pick",
        )
        if b.button("Open", type="primary", width="stretch", key="pr-open"):
            nav.open_run(pick)
