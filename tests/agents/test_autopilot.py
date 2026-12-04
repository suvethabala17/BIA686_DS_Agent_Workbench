"""Autopilot: the whole pipeline with no LLM, no API key and no network (``dsagent.agents.autopilot``)."""

from __future__ import annotations

import pytest

from dsagent.agents.graph import make_llm, resume_agents, run_agents
from dsagent.llm import load_llm_config
from tests.agents.test_graph_e2e import small_limits

KEYS = ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY")


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def test_autopilot_profile_has_no_model_and_no_fallback():
    cfg = load_llm_config().model_copy(update={"active_profile": "autopilot"})
    assert cfg.profiles["autopilot"].is_offline_recipe and cfg.profiles["autopilot"].requires_env is None
    assert cfg.profile_chain("principal") == ["autopilot"]
    llm = make_llm("autopilot", run_id="x")
    with pytest.raises(Exception):  # noqa: B017 - any call at all is a bug
        llm.complete("principal", [{"role": "user", "content": "hi"}])


@pytest.fixture(scope="module")
def churn(bench_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("autopilot")
    res = run_agents(
        bench_dir / "leaky_churn.csv",
        "Predict which customers churn. Keep recall above 70%",
        target="churned",
        profile="autopilot",
        runs_root=root,
        limits=small_limits(),
    )
    return res, root


def test_autopilot_runs_end_to_end_without_any_llm_call(churn):
    res, root = churn
    s = res.state
    assert s.mode == "autopilot" and s.stop_reason == "all runnable steps are done"
    assert res.llm.usage.requests == 0 and res.llm.usage.cost_usd == 0
    assert s.excluded_columns() == ["churn_risk_score"] and s.critic_signoff
    done = {r.tool for r in s.tool_calls if r.ok}
    assert {
        "profile_dataset", "single_feature_leakage_screen", "validation_curve", "optuna_search",
        "shap_global", "threshold_analysis", "calibration_check", "final_holdout_evaluation", "render_report",
    } <= done  # fmt: skip
    assert (root / s.run_id / "model" / "model_card.json").exists()
    assert (root / s.run_id / "export" / "pipeline.py").exists()


def test_autopilot_report_is_labelled_and_says_where_the_threshold_came_from(churn):
    res, root = churn
    md = (root / res.state.run_id / "report.md").read_text(encoding="utf-8")
    assert "Autopilot — no AI reasoning" in md
    assert "churn_risk_score" in md and "{{" not in md
    assert "cross-validation (out-of-fold) predictions from the training data" in md
    assert "chosen on the evaluation data" not in md


def test_autopilot_asks_instead_of_guessing_a_target(bench_dir, tmp_path):
    res = run_agents(
        bench_dir / "leaky_churn.csv",
        "tell me something interesting",
        profile="autopilot",
        runs_root=tmp_path,
        limits=small_limits(),
    )
    assert res.state.dataset.target is None and res.llm.usage.requests == 0
    assert not any(r.tool == "final_holdout_evaluation" for r in res.state.tool_calls)


def test_autopilot_regression_with_human_review(bench_dir, tmp_path):
    paused = run_agents(
        bench_dir / "clean_housing.csv",
        "Estimate price",
        target="price",
        profile="autopilot",
        runs_root=tmp_path,
        limits=small_limits(),
        review_decisions=True,
    )
    assert paused.paused and paused.state.mode == "autopilot"
    # resumed with no profile and no llm: the saved run knows it is an autopilot run
    res = resume_agents(paused.state.run_id, {"actions": []}, runs_root=tmp_path, profile="autopilot")
    assert not res.paused and res.state.stop_reason == "all runnable steps are done"
    assert res.llm.usage.requests == 0
    assert (tmp_path / res.state.run_id / "report.html").exists()
