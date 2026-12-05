"""The clustering path through the graph: detection, the new step, segment naming, the Critic checklist, the
report, scoring new rows, and the no-LLM recipe."""

from __future__ import annotations

import polars as pl
import pytest

from dsagent.agents.clustering import unapplied_treatment_problems
from dsagent.agents.graph import run_agents
from dsagent.core.paths import RunPaths
from dsagent.core.state import StepKind
from dsagent.tools import chat as chat_tools
from dsagent.tools.scoring import MODEL_DIR, ScoreInput, load_card, score_new_data
from tests.agents.cluster_data import ClusterBrain, blobs_csv
from tests.agents.conftest import make_llm
from tests.agents.test_graph_e2e import small_limits


@pytest.fixture(scope="module")
def clustered(tmp_path_factory):
    root = tmp_path_factory.mktemp("cluster-graph")
    data = blobs_csv(root / "shoppers.csv")
    brain = ClusterBrain()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GROQ_API_KEY", "x")
        mp.setenv("GEMINI_API_KEY", "x")
        res = run_agents(
            data, "group my customers into segments", llm=make_llm(brain, "cl"), runs_root=root, run_id="cl",
            limits=small_limits(),
        )  # fmt: skip
    return res.state, brain, root, data


def test_goal_without_target_takes_the_clustering_path_with_no_split(clustered):
    state, _, root, _ = clustered
    assert state.is_clustering and state.dataset.target is None and state.dataset.split is None
    assert not RunPaths.for_run("cl", root).test_parquet.exists()
    assert [s.kind for s in state.plan.steps] == [
        StepKind.profile, StepKind.quality, StepKind.cluster, StepKind.explain, StepKind.critique, StepKind.report,
    ]  # fmt: skip
    assert all(s.status == "done" for s in state.plan.steps)


def test_rule_segments_names_critic_and_report(clustered):
    state, brain, root, _ = clustered
    assert state.clustering.meaningful and state.clustering.k == 3
    assert [s.name for s in state.segments] == ["Alpha shoppers", "Beta shoppers", "Gamma shoppers"]
    assert {"customer_id", "currency"} <= set(state.excluded_columns())
    assert state.critic_signoff and "submit_clustering" in brain.turns
    report = (RunPaths.for_run("cl", root).dir / "report.md").read_text(encoding="utf-8")
    assert "no held-out test set" in report and "Alpha shoppers" in report and "{{ref:" not in report


def test_no_rows_of_data_reach_a_prompt(clustered):
    _, brain, _, _ = clustered
    assert not any("C100000" in p or "C100123" in p for p in brain.prompts)


def test_new_rows_are_assigned_to_the_saved_segments(clustered, tmp_path):
    _, _, root, data = clustered
    model = RunPaths.for_run("cl", root).dir / MODEL_DIR
    card = load_card(model)
    assert (
        card.task_type == "clustering" and card.n_segments == 3 and card.segment_names[0] == "Alpha shoppers"
    )
    new = tmp_path / "new.csv"
    pl.read_csv(data).head(30).drop("customer_id", "currency").write_csv(new)
    out = score_new_data(ScoreInput(model_dir=str(model), data_path=str(new)))
    assert out.n_rows == 30 and {r.segment for r in out.rows} <= {1, 2, 3}
    assert all(r.prediction == card.segment_names[r.segment - 1] for r in out.rows)


def test_autopilot_clusters_without_any_model(tmp_path, monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    res = run_agents(
        blobs_csv(tmp_path / "s.csv"), "cluster these rows", task="clustering", profile="autopilot",
        runs_root=tmp_path, run_id="ap", limits=small_limits(),
    )  # fmt: skip
    state = res.state
    assert state.mode == "autopilot" and state.clustering.k == 3 and len(state.segments) == 3
    assert state.critic_signoff and (tmp_path / "ap" / "report.html").exists()
    assert state.llm_usage["requests"] == 0


def test_prose_cannot_claim_a_treatment_the_preprocessing_lacks() -> None:
    bad = unapplied_treatment_problems("Keep the column and winsorize it before clustering.", "d1")
    assert bad and "winsorize" in bad[0]
    assert unapplied_treatment_problems("Outliers were clipped.", "d1")
    assert not unapplied_treatment_problems("Keep it; skewed numbers are log-transformed and scaled.", "d1")


@pytest.mark.parametrize("n_segments", [4, 10])
def test_chat_facts_cover_every_segment(clustered, monkeypatch, n_segments) -> None:
    state, _, root, _ = clustered
    paths = RunPaths.for_run("cl", root)
    real = chat_tools._last_output

    def widened(run, run_paths, tool_name, where=None):
        got = real(run, run_paths, tool_name, where)
        if tool_name != "cluster_profiles" or got is None:
            return got
        first = got[1]["clusters"][0]
        return got[0], {**got[1], "clusters": [{**first, "cluster": i + 1} for i in range(n_segments)]}

    class AnyValue:
        def __init__(self, *_): ...
        def value(self, _ref):
            return 1.0

    monkeypatch.setattr(chat_tools, "_last_output", widened)
    monkeypatch.setattr(chat_tools, "RefResolver", AnyValue)
    facts = chat_tools.run_facts(state, paths)
    shares = [f for f in facts if f.label.endswith(": share of rows")]
    assert len(shares) == n_segments and len(facts) <= chat_tools.MAX_FACTS
    assert sum("(all rows)" in f.label for f in facts) >= n_segments
