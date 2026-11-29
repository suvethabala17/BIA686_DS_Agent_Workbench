"""Model Builder guards: the Optuna budget is clamped by code, overfit_gap always checks the selected model."""

from __future__ import annotations

import pytest

from dsagent.agents.model_builder import ModelGuard, best_tree_family, used_trials
from dsagent.agents.runtime import ToolArgError
from dsagent.core.state import Reopen, StepKind
from tests.agents.test_critic import build


def test_optuna_trials_are_clamped_to_the_remaining_budget(small_run, runs_root):
    ctx = build(small_run, runs_root)
    g = ModelGuard(small_run, ctx, since=0, trial_budget=4)
    assert g("optuna_search", {"family": "lightgbm", "n_trials": 50})["n_trials"] == 4
    with pytest.raises(ToolArgError, match="used up"):
        g("optuna_search", {"family": "lightgbm", "n_trials": 1})
    g2 = ModelGuard(small_run, ctx, since=0, trial_budget=10)
    assert g2("optuna_search", {"family": "xgboost"})["n_trials"] == 10  # omitted -> the whole budget
    assert g2.remaining == 0


def test_overfit_gap_is_pointed_at_the_selected_model_whatever_the_llm_sent(small_run, runs_root):
    ctx = build(small_run, runs_root)
    lb = next(r for r in small_run.tool_calls if r.tool == "leaderboard")
    from dsagent.agents.common import load_tool_output

    selected = load_tool_output(ctx, lb.output_id)["selected_ref"]
    g = ModelGuard(small_run, ctx, since=0, trial_budget=0)
    assert g("overfit_gap", {"cv_ref": "some-other-model"}) == {"cv_ref": selected}
    with pytest.raises(ToolArgError, match="leaderboard first"):
        ModelGuard(small_run, ctx, since=len(small_run.tool_calls), trial_budget=0)("overfit_gap", {})


def test_trial_budget_counts_only_the_current_pass(small_run, runs_root):
    ctx = build(small_run, runs_root, trials=3)
    assert used_trials(small_run, ctx) == 3
    small_run.reopens.append(
        Reopen(step_id="s4", kind=StepKind.modeling, reason="redo", tool_call_index=len(small_run.tool_calls))
    )
    assert used_trials(small_run, ctx) == 0  # a redone tuning step gets a fresh budget
    small_run.reopens.append(
        Reopen(step_id="s6", kind=StepKind.explain, reason="again", tool_call_index=len(small_run.tool_calls))
    )
    assert small_run.pass_start() == small_run.reopens[0].tool_call_index  # explain does not redo modeling


def test_best_tree_family_comes_from_the_latest_leaderboard(small_run, runs_root):
    ctx = build(small_run, runs_root)
    assert best_tree_family(ctx, small_run) == "lightgbm"  # the only tree family trained in this fixture
