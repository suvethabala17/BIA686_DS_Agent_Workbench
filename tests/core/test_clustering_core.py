"""Core support for clustering: detecting the task from the goal, the plan, and the unsplit data."""

from __future__ import annotations

import pytest

from dsagent.core.goals import wants_clustering
from dsagent.core.plan import CLUSTERING_CHAIN, PlanError, validate_plan
from dsagent.core.run import start_run
from dsagent.core.splitting import load_train, save_unsplit
from dsagent.core.state import Plan, PlanStep, StepKind
from tests.conftest import small_frame


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("group my customers into segments", True),
        ("cluster these stores", True),
        ("segment the users", True),
        ("predict which customers will cancel", False),
        ("predict the age group of each visitor", False),
        ("tell me about this data", False),
        (None, False),
    ],
)
def test_wants_clustering(goal, expected):
    assert wants_clustering(goal) is expected


def test_clustering_run_keeps_every_row_and_creates_no_test_split(tmp_path):
    csv = tmp_path / "d.csv"
    small_frame().write_csv(csv)
    state, df = start_run(csv, goal="anything", task="clustering", runs_root=tmp_path / "runs", run_id="c")
    assert state.is_clustering and state.dataset.split is None and state.goal.metric is None
    save_unsplit(state, df, runs_root=tmp_path / "runs")
    assert load_train(state, tmp_path / "runs").height == df.height == 400
    assert not (tmp_path / "runs" / "c" / "data" / "test.parquet").exists()
    with pytest.raises(ValueError, match="target"):
        start_run(csv, goal="g", target="y", task="clustering", runs_root=tmp_path / "runs", run_id="d")


def test_a_plan_may_not_mix_the_two_paths():
    def plan(*kinds):
        return Plan(steps=[PlanStep(id=f"s{i}", kind=k, agent="model_builder") for i, k in enumerate(kinds)])

    assert StepKind.cluster in CLUSTERING_CHAIN and StepKind.modeling not in CLUSTERING_CHAIN
    for kind, clustering in ((StepKind.modeling, True), (StepKind.cluster, False)):
        with pytest.raises(PlanError, match=kind.value):
            validate_plan(plan(kind), clustering=clustering)
