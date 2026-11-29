"""Analysis page: the live run view while a run executes, then the results tabs."""

from __future__ import annotations

import streamlit as st

from dsagent import service
from ui import components as C
from ui import nav
from ui.components import esc, fmt, plain
from ui.results import render_results

POLL_SECONDS = 1.5
STATE_STYLE = {
    "running": ("RUNNING", "#FFFFFF", C.BLUE),
    "finished": ("COMPLETE", "#FFFFFF", C.GREEN),
    "stopped": ("STOPPED EARLY", "#1F2933", C.ORANGE),
    "failed": ("FAILED", "#FFFFFF", C.VERM),
    "interrupted": ("INTERRUPTED", "#1F2933", C.ORANGE),
}


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_results(run_key: str, version: str) -> service.RunResults:
    return service.load_results(run_key)


def results_for(run_key: str) -> service.RunResults:
    return _cached_results(run_key, service.results_version(run_key))


def _feed(status: service.RunStatus) -> None:
    rows = []
    for t in reversed(status.tools[-14:]):
        color, mark = (C.GREEN, "✓") if t.ok else (C.VERM, "✕")
        ok = f'<span style="color:{color};font-weight:700">{mark}</span>'
        rows.append(
            [
                esc(t.at[11:19]),
                esc(t.agent_label),
                f"<code>{esc(t.tool)}</code>",
                ok,
                esc(f"{t.seconds:.1f}s"),
            ]
        )
    if not rows:
        st.caption("Waiting for the first tool call…")
        return
    st.markdown(
        C.html_table(
            ["Time", "Agent", "Tool", "OK", "Took"], rows, widths=["16%", "28%", "38%", "8%", "10%"]
        ),
        unsafe_allow_html=True,
    )


def render_live(status: service.RunStatus) -> None:
    C.stepper(status.stages)
    k = st.columns(5)
    k[0].markdown(
        C.kpi(
            "Elapsed",
            C.fmt_secs(status.elapsed_s),
            status.current_label or ("finished" if status.done else "starting"),
        ),
        unsafe_allow_html=True,
    )
    k[1].markdown(
        C.kpi(
            "Tokens",
            fmt(status.tokens_in + status.tokens_out),
            f"{fmt(status.tokens_in)} in / {fmt(status.tokens_out)} out",
        ),
        unsafe_allow_html=True,
    )
    k[2].markdown(
        C.kpi("Cost so far", C.fmt_cost(status.cost_usd), f"{status.requests} LLM requests"),
        unsafe_allow_html=True,
    )
    k[3].markdown(
        C.kpi("Tool calls", fmt(status.n_tools), f"{status.n_tool_errors} with an error"),
        unsafe_allow_html=True,
    )
    k[4].markdown(C.kpi("Profile", status.profile or "n/a", status.data), unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Live tool calls")
        _feed(status)
    with right:
        st.markdown("#### What the system has decided")
        if status.notes:
            for n in status.notes:
                C.callout("policy" if n.startswith("Policy") else "warn", esc(n))
        else:
            st.caption("Nothing to flag yet. Data problems and exclusions appear here as they are found.")


@st.fragment(run_every=POLL_SECONDS)
def _live_fragment(run_key: str) -> None:
    """Re-runs by itself every couple of seconds without redrawing the rest of the page. When the run ends it
    triggers one full rerun so the results appear."""
    status = service.get_status(run_key)
    render_live(status)
    if status.done:
        st.rerun()


def _header(status: service.RunStatus) -> None:
    label, fg, bg = STATE_STYLE.get(status.state, (status.state.upper(), C.INK, "#DDE3EA"))
    st.markdown(
        f'<h2 style="margin:0">Analysis {C.badge(label, fg, bg)}</h2><div class="dsa-muted" style="margin:.2rem 0 .8rem 0">'
        f"{esc(status.data)} · run <code>{esc(status.run_id)}</code>"
        + (f" · profile {esc(status.profile)}" if status.profile else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown("## BIA686 DS Agent Workbench")
    st.markdown(
        "Upload a table, say what you want to find out, and a team of agents profiles the data, hunts for leakage and "
        "quality problems, builds and tunes models, explains them, and has a critic check the work before the held-out "
        "test split is opened. **Tools compute every number; agents only decide and explain.**"
    )
    a, b, c = st.columns(3)
    a.markdown(
        C.kpi("1 · Choose data", "Sidebar", "Upload a file or pick a demo dataset with planted problems."),
        unsafe_allow_html=True,
    )
    b.markdown(
        C.kpi(
            "2 · State the goal",
            "Plain words",
            "Optionally name the target column, or let the agents decide.",
        ),
        unsafe_allow_html=True,
    )
    c.markdown(
        C.kpi(
            "3 · Watch and review",
            "Live",
            "Follow each agent, then read the report, charts and Critic checks.",
        ),
        unsafe_allow_html=True,
    )
    st.write("")
    runs = service.list_runs(include_evals=False)
    if runs:
        st.markdown("#### Recent runs")
        for r in runs[:3]:
            st.markdown(f"- `{r.run_id}` · {esc(r.dataset)} · {plain(r.goal)[:90]} · {r.state}")
        st.caption("Open any of them from the Past runs page.")
    else:
        C.empty_state(
            "No analyses yet",
            "Start one from the sidebar. The demo dataset leaky_churn is a good first try (about 2 minutes).",
        )


def render() -> None:
    C.inject_css()
    run_key = st.session_state.get("run_key") or st.query_params.get("run")
    if not run_key:
        render_welcome()
        return
    try:
        status = service.get_status(run_key)
    except service.ServiceError as exc:
        st.error(str(exc))
        st.session_state.pop("run_key", None)
        return
    st.session_state["run_key"] = run_key
    st.query_params["run"] = run_key
    _header(status)
    if not status.done:
        _live_fragment(run_key)
        return
    if status.state in ("failed", "interrupted"):
        C.callout(
            "crit",
            f"<b>The run did not finish.</b> {esc(status.error or status.stop_reason or 'The process that was running it ended.')}",
        )
    elif status.state == "stopped":
        C.callout("warn", f"<b>The run stopped early.</b> {esc(status.stop_reason or '')}")
    with st.expander("Run timeline", expanded=status.state != "finished"):
        render_live(status)
    try:
        res = results_for(run_key)
    except service.ServiceError as exc:
        st.warning(str(exc))
        return
    render_results(run_key, res)
    nav.link_back()
