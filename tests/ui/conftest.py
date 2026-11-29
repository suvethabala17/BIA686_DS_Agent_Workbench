"""Fixtures for the UI tests: saved runs made once per session with the scripted fake LLM (no network), and a
temp service configuration so the UI reads them instead of the real ./runs."""

from __future__ import annotations

import json
import shutil

import pytest

from dsagent import service
from tests.agents.conftest import make_llm
from tests.agents.fakes import GOAL, PipelineBrain
from tests.agents.test_graph_e2e import small_limits


def _run(bench_dir, brain) -> str:
    run_id = service.start_run(
        bench_dir / "leaky_churn.csv", GOAL, profile="dev", llm=make_llm(brain, "ui"), limits=small_limits()
    )
    assert service.wait(run_id, 900)
    return run_id


def scorecard(eval_id: str, leaks: float, same: float) -> dict:
    """A scorecard with the shape ``dsagent.evals.scorecard`` writes (only the parts the UI reads)."""
    prof = {
        "n_runs": 8,
        "n_completed": 8,
        "problems_detected": 4,
        "problems_planted": 4,
        "leaks_excluded_rate": leaks,
        "wrong_exclusions": 0,
        "critical_false_alarms_on_clean": 0,
        "decision_accuracy": 1.0,
        "verify_pass_rate": 1.0,
        "signoff_rate": 1.0,
        "within_noise_rate": 0.75,
        "tool_error_rate": 0.1,
        "cost_usd_per_run": 0.018,
        "seconds_per_run": 150.0,
        "consistency": {"groups": 4, "same_exclusions": same, "exclusion_jaccard": same, "same_family": 0.9},
    }
    return {
        "eval_id": eval_id,
        "generated": "2026-11-21T02:00:00+00:00",
        "total_cost_usd": 0.31,
        "n_runs": 8,
        "headline": {"profile": "claude_dev", "lines": [f"Leaky columns excluded: {leaks:.0%}", "Cost $0.018 per run"]},
        "profiles": {"claude_dev": prof},
        "by_profile_dataset": {"claude_dev": {}},
        "detection_matrix": {
            "problems": ["leaky_churn.leak", "temporal_default.post_event"],
            "kinds": {},
            "profiles": ["claude_dev"],
            "cells": {
                "leaky_churn.leak": {"claude_dev": {"detected": 2, "n": 2}},
                "temporal_default.post_event": {"claude_dev": {"detected": 1, "n": 2}},
            },
        },
        "naive_comparison": [
            {"dataset": "leaky_churn", "profile": "claude_dev", "leaky": True, "metric": "roc_auc",
             "ours_cv": 0.72, "ours_test": 0.70, "naive_cv": 1.0, "naive_test": 1.0, "cv_inflation": 0.28},
            {"dataset": "clean_housing", "profile": "claude_dev", "leaky": False, "metric": "rmse",
             "ours_cv": 58000.0, "ours_test": 57000.0, "naive_cv": 63000.0, "naive_test": 60000.0, "cv_inflation": -5000.0},
        ],
        "failures": [{"key": "claude_dev__temporal_default__r2", "profile": "claude_dev", "dataset": "temporal_default",
                      "problems": ["leak NOT excluded: collections_date"]}],
        "runs": [],
    }  # fmt: skip


@pytest.fixture(scope="session")
def ui_env(bench_dir, tmp_path_factory):
    """Service pointed at temp dirs holding two saved runs and two evals. Yields a dict of ids."""
    mp = pytest.MonkeyPatch()
    mp.setenv("GROQ_API_KEY", "x")
    mp.setenv("GEMINI_API_KEY", "x")
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    root = tmp_path_factory.mktemp("ui")
    before = (service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir)
    service.configure(runs_root=root / "runs", evals_root=root / "evals", data_dir=bench_dir)
    # 1. the Phase 4 failure mode: leak labelled "high", no decision by the Principal -> policy excludes it
    good = _run(bench_dir, PipelineBrain(leak_severity="high", review="none"))
    # 2. the Principal overrides a policy exclusion: the Critic blocks, the held-out split stays sealed
    blocked = _run(
        bench_dir,
        PipelineBrain(
            review="override",
            critic=[{"verdict": "sign_off"}, {"verdict": "block", "reason": "The leaked column is still in the model."}],
        ),
    )
    for name, leaks, same in (("phase4", 0.83, 0.62), ("phase4b", 1.0, 0.9)):
        d = root / "evals" / name
        (d / "runs").mkdir(parents=True)
        (d / "scorecard.json").write_text(json.dumps(scorecard(name, leaks, same)), encoding="utf-8")
    # an eval run reachable by key
    shutil.copytree(root / "runs" / good, root / "evals" / "phase4b" / "runs" / good)
    yield {"good": good, "blocked": blocked, "eval_key": f"eval:phase4b/{good}", "root": root}
    service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir = before
    mp.undo()
