"""Page registry, so a page can send the user to another one (``st.switch_page`` needs the page object)."""

from __future__ import annotations

from typing import Any

import streamlit as st

PAGES: dict[str, Any] = {}  # filled by ui/app.py on every run: "analysis" | "past_runs" | "evaluation"


def open_run(run_key: str) -> None:
    """Show ``run_key`` on the Analysis page."""
    st.session_state["run_key"] = run_key
    st.query_params["run"] = run_key
    page = PAGES.get("analysis")
    if page is not None:
        st.switch_page(page)
    else:  # a bare page test: just rerun
        st.rerun()


def link_back() -> None:
    """Nothing to render today; kept so pages share one place to add cross-links later."""
    return None
