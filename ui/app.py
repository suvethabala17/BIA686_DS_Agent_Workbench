"""BIA686 DS Agent Workbench: Streamlit entry point.

    uv run streamlit run ui/app.py

The UI only talks to ``dsagent.service``; it never imports agent code. Navigation: Analysis (live run +
results), Past runs, Evaluation. The "New analysis" form lives in the sidebar on every page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# `uv run streamlit run ui/app.py` puts ui/ on sys.path, not the repo root: add it so `import ui.*` works.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dsagent import service  # noqa: E402
from ui import components as C  # noqa: E402
from ui import nav  # noqa: E402
from ui.views import analysis, evaluation, past_runs  # noqa: E402

NO_TARGET = "Let the agents decide"
UPLOAD, DEMO = "Upload a file", "Demo dataset"


def _stored_upload(file) -> str | None:
    """Save the uploaded file once per upload and return its path (the target dropdown needs its columns)."""
    cache = st.session_state.setdefault("_uploads", {})
    if file.file_id not in cache:
        try:
            cache[file.file_id] = str(service.save_upload(file.name, file.getvalue()))
        except service.ServiceError as exc:
            st.error(str(exc))
            return None
    return cache[file.file_id]


def new_analysis_form() -> None:
    st.header("New analysis")
    source = st.radio("Data source", [UPLOAD, DEMO], horizontal=True, label_visibility="collapsed", key="src")
    path: str | None = None
    columns: list[str] = []
    default_target: str | None = None
    default_goal = ""
    time_column: str | None = None
    ds_key = "upload"
    if source == UPLOAD:
        f = st.file_uploader(
            "CSV, Parquet or Excel", type=["csv", "tsv", "parquet", "xlsx", "xls"], key="file"
        )
        if f is not None:
            path = _stored_upload(f)
            ds_key = f.file_id
    else:
        bench = service.list_benchmarks()
        if not bench:
            st.info("No demo datasets found (data/benchmarks).")
        else:
            names = [b.name for b in bench]
            pick = st.selectbox(
                "Demo dataset",
                names,
                key="bench",
                index=names.index("leaky_churn") if "leaky_churn" in names else 0,
            )
            b = next(x for x in bench if x.name == pick)
            st.caption(b.description)
            path, default_target, default_goal, time_column, ds_key = (
                b.path,
                b.target,
                b.suggested_goal,
                b.time_column,
                b.name,
            )
    if path:
        try:
            columns = [c.name for c in service.dataset_columns(path).columns]
        except service.ServiceError as exc:
            st.error(str(exc))
            path = None
    options = [NO_TARGET, *columns]
    idx = options.index(default_target) if default_target in options else 0
    target = st.selectbox(
        "Target column",
        options,
        index=idx,
        key=f"target-{ds_key}",
        disabled=not columns,
        help="What to predict. Leave it to the agents if you are not sure.",
    )
    goal = st.text_area(
        "What do you want to find out?",
        value=default_goal,
        key=f"goal-{ds_key}",
        height=96,
        placeholder="e.g. predict which customers will churn and what drives it",
    )
    profs = service.list_profiles()
    names = [p.name for p in profs]
    chosen = st.selectbox("LLM profile", names, index=0, key="profile", format_func=lambda n: n)
    prof = next(p for p in profs if p.name == chosen)
    st.caption(prof.hint)
    if not prof.key_set:
        st.warning(f"{prof.key_env} is not set; the run falls back to another profile if it can.")
    if columns:
        with st.expander("Advanced"):
            tc = st.selectbox(
                "Time column (optional)",
                ["none", *columns],
                index=(["none", *columns].index(time_column) if time_column in columns else 0),
                key=f"time-{ds_key}",
            )
            time_column = None if tc == "none" else tc
    busy = service.active_run()
    if busy:
        st.info("A run is in progress. One run at a time keeps this laptop responsive.")
    if st.button(
        "Run analysis",
        type="primary",
        width="stretch",
        disabled=not (path and goal.strip()) or bool(busy),
        key="run",
    ):
        try:
            run_id = service.start_run(
                path, goal.strip(), None if target == NO_TARGET else target, chosen, time_column=time_column
            )
        except service.ServiceError as exc:
            st.error(str(exc))
        else:
            nav.open_run(run_id)


def main() -> None:
    st.set_page_config(
        page_title="DS Agent Workbench", page_icon="📊", layout="wide", initial_sidebar_state="expanded"
    )
    C.inject_css()
    pages = {
        "analysis": st.Page(
            analysis.render, title="Analysis", icon=":material/analytics:", url_path="analysis", default=True
        ),
        "past_runs": st.Page(
            past_runs.render, title="Past runs", icon=":material/history:", url_path="past-runs"
        ),
        "evaluation": st.Page(
            evaluation.render, title="Evaluation", icon=":material/fact_check:", url_path="evaluation"
        ),
    }
    nav.PAGES.update(pages)
    current = st.navigation(list(pages.values()))
    with st.sidebar:
        new_analysis_form()
    current.run()


main()
