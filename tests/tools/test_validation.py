"""``render_validation_doc``: built from saved outputs and recorded decisions only. The runs it documents are
made in Autopilot mode, so no LLM is involved at any point."""

from __future__ import annotations

import pytest

from dsagent.agents.graph import run_agents
from dsagent.core.context import ToolContext
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.run import start_run
from dsagent.tools.reporting import fmt
from dsagent.tools.validation import ValidationDocInput, render_validation_doc
from tests.agents.cluster_data import blobs_csv
from tests.agents.test_graph_e2e import small_limits

SECTIONS = (
    "## 1. Purpose and goal",
    "## 2. Data source",
    "## 3. Data quality issues",
    "## 4. Excluded columns",
    "## 5. Playbooks applied",
    "## 6. Methodology",
    "## 7. Performance",
    "## 8. Explainability",
    "## 9. Critic checklist",
    "## 10. Human approvals and overrides",
    "## 11. What went wrong and how it was handled",
    "## 12. Limitations",
    "## 13. Reproducibility",
)


def read(root, state, name="model_validation.md") -> str:
    return (RunPaths.for_run(state.run_id, root).dir / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def churn(bench_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("validation")
    res = run_agents(
        bench_dir / "leaky_churn.csv",
        "Predict which insurance customers churn. Keep recall above 70%",
        target="churned",
        profile="autopilot",
        runs_root=root,
        limits=small_limits(),
    )
    return res.state, root


def test_the_run_writes_the_document_in_both_formats(churn):
    state, root = churn
    md = read(root, state)
    assert [h for h in SECTIONS if h not in md] == []
    assert md.index("## 1. ") < md.index("## 9. ") < md.index("## 13. ")
    assert "<html" in read(root, state, "model_validation.html").lower()[:2000]
    assert "{{ref:" not in md
    assert {"model_validation.md", "model_validation.html"} <= {a.path for a in state.artifacts}


def test_the_document_quotes_tool_outputs_and_recorded_decisions(churn):
    state, root = churn
    md = read(root, state)
    paths = RunPaths.for_run(state.run_id, root)
    record = next(r for r in state.tool_calls if r.tool == "final_holdout_evaluation")
    for metric in load_output(paths, record.output_id)["output"]["metrics"]:
        assert fmt(metric["test"]) in md and fmt(metric["cv_mean"]) in md
    assert state.dataset.sha256 in md and state.dataset.split.test_sha256 in md
    assert "churn_risk_score" in md
    assert "fairness_sensitive_domain" in md and 'the goal mentions "insurance"' in md
    assert "recall_precision_goal" in md and "Autopilot" in md and "pipeline.py" in md


def test_running_the_tool_again_adds_no_second_artifact_and_reads_no_held_out_data(churn):
    state, root = churn
    state = state.model_copy(deep=True)
    before = len(state.artifacts)
    out = render_validation_doc(ToolContext.from_run(state, root), ValidationDocInput())
    assert out.run_completed and out.n_sections >= len(SECTIONS)
    assert len(state.artifacts) == before
    assert [r.tool for r in state.tool_calls].count("final_holdout_evaluation") == 1


def test_a_run_that_stopped_early_says_so(bench_dir, tmp_path):
    state, df = start_run(
        bench_dir / "leaky_churn.csv", goal="Predict churn", runs_root=tmp_path, limits=small_limits()
    )
    ctx = ToolContext.from_frame(df, scope="pre_split")
    ctx.state, ctx.paths = state, RunPaths.for_run(state.run_id, tmp_path)
    out = render_validation_doc(ctx, ValidationDocInput())
    md = read(tmp_path, state)
    assert not out.run_completed and "did not reach its final result" in md
    assert "The final evaluation did not run" in md and "No column was excluded" in md


def test_a_clustering_run_documents_the_choice_of_k_and_stability(tmp_path):
    res = run_agents(
        blobs_csv(tmp_path / "s.csv"), "cluster these rows", task="clustering", profile="autopilot",
        runs_root=tmp_path, run_id="v", limits=small_limits(),
    )  # fmt: skip
    md = read(tmp_path, res.state)
    assert "no held-out test set" in md and "Choice of k" in md and "Stability" in md
    assert "clustering_segmentation" in md and "## 9. Critic checklist" in md
