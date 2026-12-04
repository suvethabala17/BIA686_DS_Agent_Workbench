"""Streamlit AppTest smoke tests: every page and every results tab renders from a saved run, with no exception.

The UI imports only ``dsagent.service``; these tests also check what each tab SHOWS (numbers come from the saved run).
"""

from __future__ import annotations

import ast
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

from dsagent import service

TIMEOUT = 60


def page_script(call: str):
    """An AppTest script that renders one page function (they all read ``st.session_state['run_key']``)."""
    src = f"import streamlit as st\nfrom ui.views import analysis, past_runs, evaluation\n{call}\n"
    return AppTest.from_string(src, default_timeout=TIMEOUT)


def all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info]
    parts += [w.value for w in at.warning] + [e.value for e in at.error] + [e.label for e in at.expander]
    return "\n".join(str(p) for p in parts)


def run_analysis(run_key: str) -> AppTest:
    at = page_script("analysis.render()")
    at.session_state["run_key"] = run_key
    return at.run()


def tab_text(at: AppTest, label: str) -> str:
    tab = next(t for t in at.tabs if t.label == label)
    parts = [m.value for m in tab.markdown] + [c.value for c in tab.caption] + [e.label for e in tab.expander]
    parts += [i.value for i in tab.info]
    return "\n".join(str(p) for p in parts)


def charts(at: AppTest, label: str) -> int:
    tab = next(t for t in at.tabs if t.label == label)
    return len(tab.get("plotly_chart"))


# ---- the architecture rule ------------------------------------------------------------------------------------
def test_the_ui_imports_the_service_not_agent_internals():
    banned = ("dsagent.agents", "dsagent.core", "dsagent.tools", "dsagent.llm", "dsagent.evals", "litellm")
    for f in pathlib.Path("ui").rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            assert not [m for m in mods if m.startswith(banned)], (f, mods)


# ---- results tabs ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def good(ui_env) -> AppTest:
    return run_analysis(ui_env["good"])


def test_the_results_page_has_all_eight_tabs_and_no_exception(good):
    assert not good.exception
    assert [t.label for t in good.tabs] == [
        "Overview",
        "Data Quality",
        "Features",
        "Models",
        "Tuning",
        "Explain",
        "Critic",
        "Report & Logs",
    ]


def test_overview_shows_the_headline_cards_summary_and_policy_callout(good, ui_env):
    res = service.load_results(ui_env["good"])
    text = tab_text(good, "Overview")
    for label in ("Selected model", "CV roc auc","Held-out roc auc", "Baseline (dummy)", "Critic sign-off", "Columns excluded"):
        assert label in text, label
    assert f"{res.headline['cv_mean']:.4f}" in text and f"{res.headline['test_score']:.4f}" in text
    assert "Signed off" in text
    assert "Excluded automatically by policy" in text and "churn_risk_score" in text
    assert "Executive summary" in text and "{{" not in text


def test_data_quality_shows_cards_badges_evidence_and_the_decision_kinds(good):
    text = tab_text(good, "Data Quality")
    assert "churn_risk_score" in text and "Evidence (" in text
    assert "dsa-badge" in text and "POLICY" in text  # the policy decision, not a Principal decision
    assert "output_id" not in text and "single_feature_leakage_screen-" in text  # ids only inside the evidence expander


def test_features_models_tuning_explain_critic_tabs_render_their_content(good):
    assert "Baseline" in tab_text(good, "Features") and charts(good, "Features") >= 1
    models = tab_text(good, "Models")
    assert "Selected:" in models and "selected" in models
    assert charts(good, "Models") >= 3  # leaderboard bar + confusion matrix + ROC
    tuning = tab_text(good, "Tuning")
    assert "Recommendation:" in tuning and "Learning curve" in tuning and "Optuna search" in tuning
    assert charts(good, "Tuning") >= 5  # 3 validation curves + learning curve + optuna history/importance
    explain = tab_text(good, "Explain")
    assert "Individual predictions in plain language" in explain and charts(good, "Explain") >= 3
    critic = tab_text(good, "Critic")
    assert "Signed off." in critic and "Number verification" in critic and "Leakage" in critic and "Methodology" in critic


def test_critic_tab_lists_pass_badges_and_the_mandatory_check(good):
    tab = next(t for t in good.tabs if t.label == "Critic")
    html = "".join(m.value for m in tab.markdown)
    assert "Every column the leakage tools flagged as critical is excluded" in html
    assert "dsa-badge" in html and ">pass<" in html


def test_report_and_logs_offer_downloads_a_trace_and_per_agent_cost(good):
    text = tab_text(good, "Report & Logs")
    assert "Downloads" in text and "Tokens and cost per agent" in text and "Tool calls" in text and "Trace" in text
    tab = next(t for t in good.tabs if t.label == "Report & Logs")
    html = "".join(m.value for m in tab.markdown)
    assert "Principal" in html and "Model Builder" in html and "render_report" in html


def test_a_blocked_run_shows_the_override_and_the_blocked_critic(ui_env):
    at = run_analysis(ui_env["blocked"])
    assert not at.exception
    overview = tab_text(at, "Overview")
    assert "Override." in overview and "churn_risk_score" in overview and "Not signed off" in overview
    assert "Run stopped early" in overview or "stopped early" in all_text(at)
    quality = "".join(m.value for m in next(t for t in at.tabs if t.label == "Data Quality").markdown)
    assert "OVERRIDE" in quality
    assert "Blocked." in tab_text(at, "Critic")
    assert "not run" in overview  # the held-out score was never produced


def test_an_eval_run_opens_by_its_key(ui_env):
    at = run_analysis(ui_env["eval_key"])
    assert not at.exception and len(at.tabs) == 8


# ---- live view -----------------------------------------------------------------------------------------------------
def test_the_live_view_shows_the_timeline_feed_and_running_totals(bench_dir, ui_env):
    from tests.agents.conftest import make_llm
    from tests.agents.fakes import GOAL
    from tests.agents.test_graph_e2e import small_limits
    from tests.agents.test_service import Gated

    brain = Gated()
    run_id = service.start_run(
        bench_dir / "leaky_churn.csv", GOAL, profile="dev", llm=make_llm(brain, "live"), limits=small_limits()
    )
    try:
        assert brain.entered.wait(60)
        at = run_analysis(run_id)
        assert not at.exception
        text = all_text(at)
        html = "".join(m.value for m in at.markdown)
        assert "RUNNING" in html and "dsa-stepper" in html and "dsa-step running" in html
        assert "Principal: plan" in html and "Live tool calls" in text and "Elapsed" in html and "Cost so far" in html
        assert len(at.tabs) == 0  # no results tabs until the run is done
    finally:
        brain.gate.set()
        service.wait(run_id, 900)
    done = run_analysis(run_id)
    assert not done.exception and len(done.tabs) == 8


# ---- other pages -----------------------------------------------------------------------------------------------------
def test_the_welcome_page_without_a_run(ui_env):
    at = page_script("analysis.render()").run()
    assert not at.exception
    assert "BIA686 DS Agent Workbench" in all_text(at) and "Recent runs" in all_text(at)


def test_past_runs_lists_runs_from_the_app_and_from_evals(ui_env):
    at = page_script("past_runs.render()").run()
    assert not at.exception
    html = "".join(m.value for m in at.markdown)
    assert ui_env["good"] in html and ui_env["blocked"] in html and "eval phase4b" in html
    assert at.button(key="pr-open") is not None
    assert [o for o in at.selectbox(key="pr-pick").options if ui_env["good"] in o] or at.selectbox(key="pr-pick").options
    at.text_input(key="pr-text").set_value("no-such-thing").run()
    assert "0 of" in all_text(at)


def test_evaluation_page_shows_phase4_and_phase4b_side_by_side(ui_env):
    at = page_script("evaluation.render()").run()
    assert not at.exception
    assert at.multiselect(key="eval-pick").value == ["phase4", "phase4b"]
    html = "".join(m.value for m in at.markdown)
    assert "Headline numbers" in all_text(at) and "phase4b" in html and "Leaky columns excluded" in html
    assert "83%" in html and "100%" in html  # leaks excluded: phase4 vs phase4b, from the scorecards
    assert "Naive AutoML comparison" in all_text(at) and "leak NOT excluded" in html
    assert len(at.get("plotly_chart")) == 1  # the detection matrix


def test_the_sidebar_form_in_the_entry_script(ui_env):
    app = pathlib.Path(__file__).resolve().parents[2] / "ui" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=TIMEOUT).run()
    assert not at.exception
    assert [h.value for h in at.sidebar.header] == ["New analysis"]
    assert at.sidebar.radio(key="src").value == "Upload a file"
    assert at.sidebar.button(key="run").disabled  # no file, no goal
    assert at.sidebar.selectbox(key="profile").options == ["autopilot", "claude_dev", "claude", "backup", "dev"]
    at.sidebar.radio(key="src").set_value("Demo dataset").run()
    assert not at.exception
    assert at.sidebar.selectbox(key="bench").value == "leaky_churn"
    assert at.sidebar.selectbox(key="target-leaky_churn").value == "churned"
    assert "Let the agents decide" in at.sidebar.selectbox(key="target-leaky_churn").options
    assert "churn" in at.sidebar.text_area(key="goal-leaky_churn").value
    assert not at.sidebar.button(key="run").disabled


def test_the_text_helpers_neutralise_html_and_math():
    from ui.components import esc, plain

    assert esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert "$" not in plain("costs $5 and $6").replace("\\$", "")
    assert esc(None) == ""
