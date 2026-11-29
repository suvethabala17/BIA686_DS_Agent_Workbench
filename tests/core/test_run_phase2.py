"""Phase 2 additions to core: deferred target/split, decisions on RunState, the metrics tool."""

from __future__ import annotations

import pytest

from dsagent.core.run import set_target_and_split, start_run
from dsagent.core.splitting import SplitError, load_train
from dsagent.core.state import Decision, EvidenceRef, load_state
from dsagent.tools import profiling as P


def test_start_run_makes_no_split_until_the_target_is_known(small_csv, runs_root):
    state, df = start_run(small_csv, goal="predict y", runs_root=runs_root, run_id="d1")
    assert state.dataset.target is None and state.dataset.split is None
    assert not (runs_root / "d1" / "data" / "train.parquet").exists()
    with pytest.raises(SplitError):
        load_train(state, runs_root)

    set_target_and_split(state, df, "y", runs_root=runs_root)
    assert (state.dataset.target, state.dataset.task_type, state.goal.target) == ("y", "binary", "y")
    assert state.dataset.split.n_train + state.dataset.split.n_test == 400
    assert load_state("d1", runs_root) == state  # persisted
    with pytest.raises(SplitError, match="exactly once"):  # the held-out split is still created once
        set_target_and_split(state, df, "y", runs_root=runs_root)


def test_set_target_rejects_unusable_columns(small_csv, runs_root):
    state, df = start_run(small_csv, goal="g", runs_root=runs_root, run_id="d2")
    with pytest.raises(ValueError, match="not a column"):
        set_target_and_split(state, df, "nope", runs_root=runs_root)
    assert state.dataset.split is None


def test_list_metrics_tool_matches_the_registry(train_ctx):
    out = P.list_metrics_for_task(train_ctx, P.ListMetricsInput(task_type="binary"))
    assert {m.name for m in out.metrics} == {"roc_auc", "pr_auc", "f1", "log_loss", "accuracy"}
    assert out.default_metric == "roc_auc" and "roc_auc (higher is better)" in out.summary
    reg = P.list_metrics_for_task(train_ctx, P.ListMetricsInput(task_type="regression"))
    assert [m.name for m in reg.metrics if not m.higher_is_better] == ["rmse", "mae"]


def dec(i, action, column, status="approved"):
    return Decision(
        id=f"D{i}",
        action=action,
        column=column,
        rationale="r",
        evidence=[EvidenceRef(output_id="t-001", field="x")],
        status=status,
        auto_approved=status == "approved",
    )


def test_excluded_columns_use_approved_decisions_only(small_run):
    small_run.decisions = [
        dec(1, "exclude_column", "a"),
        dec(2, "exclude_column", "b", status="pending_approval"),
        dec(3, "exclude_column", "c"),
        dec(4, "keep_column", "c"),  # a later approved keep overrides the exclusion
        dec(5, "note", None),
        dec(6, "exclude_column", "d", status="rejected"),
    ]
    assert small_run.excluded_columns() == ["a"]


def test_view_for_lists_findings_columns_and_decisions_compactly(small_run):
    from dsagent.core.state import Finding

    small_run.findings.append(
        Finding(
            id="F1", agent="a", category="leakage", severity="critical", title="t", detail="d", columns=["x"]
        )
    )
    small_run.decisions.append(dec(1, "exclude_column", "x"))
    v = small_run.view_for("principal")
    assert v["findings"][0]["columns"] == ["x"]
    assert v["decisions"] == [{"id": "D1", "action": "exclude_column", "column": "x", "status": "approved"}]
    assert len(str(v)) < 3000
