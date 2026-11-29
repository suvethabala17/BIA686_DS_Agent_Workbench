from __future__ import annotations

import json

import pytest

from dsagent.core.context import ToolContext
from dsagent.core.outputs import TOOL_REGISTRY, ToolInput, ToolOutput, input_hash, load_output, tool
from dsagent.core.state import load_state


class EchoIn(ToolInput):
    n: int = 1


class EchoOut(ToolOutput):
    doubled: int


@tool("_test_echo")
def echo(ctx: ToolContext, inp: EchoIn) -> EchoOut:
    """Double a number (test tool)."""
    if inp.n < 0:
        raise ValueError("negative")
    return EchoOut(summary=f"doubled {inp.n}", doubled=inp.n * 2)


def test_tool_is_registered_with_schema_and_doc():
    spec = TOOL_REGISTRY["_test_echo"]
    assert spec.input_model is EchoIn and spec.output_model is EchoOut
    assert "Double a number" in spec.description
    assert "n" in spec.input_model.model_json_schema()["properties"]


def test_output_saved_with_record_and_state_updated(small_run, runs_root):
    ctx = ToolContext.from_run(small_run, runs_root, agent="tester")
    out = echo(ctx, EchoIn(n=21))
    assert out.doubled == 42 and out.output_id == "_test_echo-001"
    doc = load_output(ctx.paths, out.output_id)
    assert doc["output"]["doubled"] == 42 and doc["input"] == {"n": 21}
    rec = doc["record"]
    assert rec["tool"] == "_test_echo" and rec["agent"] == "tester" and rec["ok"] is True
    assert rec["input_hash"] == input_hash(EchoIn(n=21))
    # RunState got the record and state.json on disk reflects it
    assert [c.output_id for c in small_run.tool_calls] == ["_test_echo-001"]
    assert [c.output_id for c in load_state(small_run.run_id, runs_root).tool_calls] == ["_test_echo-001"]


def test_output_ids_increment(small_run, runs_root):
    ctx = ToolContext.from_run(small_run, runs_root)
    ids = [echo(ctx, EchoIn(n=i)).output_id for i in range(3)]
    assert ids == ["_test_echo-001", "_test_echo-002", "_test_echo-003"]
    assert len(list((runs_root / small_run.run_id / "outputs").glob("*.json"))) == 3


def test_failures_are_recorded_then_reraised(small_run, runs_root):
    ctx = ToolContext.from_run(small_run, runs_root)
    with pytest.raises(ValueError, match="negative"):
        echo(ctx, EchoIn(n=-1))
    (rec,) = small_run.tool_calls
    assert rec.ok is False and "negative" in rec.error
    doc = json.loads((runs_root / small_run.run_id / "outputs" / f"{rec.output_id}.json").read_text())
    assert doc["output"] is None and doc["record"]["ok"] is False


def test_without_a_run_nothing_is_written_but_id_is_still_set(train_ctx, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = echo(train_ctx, EchoIn(n=2))
    assert out.output_id == "_test_echo-001" and out.doubled == 4
    assert list(tmp_path.iterdir()) == []


def test_inputs_reject_unknown_fields():
    with pytest.raises(ValueError):
        EchoIn(n=1, bogus=2)


def test_input_hash_is_stable_and_input_sensitive():
    assert input_hash(EchoIn(n=1)) == input_hash(EchoIn(n=1))
    assert input_hash(EchoIn(n=1)) != input_hash(EchoIn(n=2))


def test_every_public_tool_is_registered_with_a_docstring():
    import dsagent.tools.charts  # noqa: F401
    import dsagent.tools.profiling  # noqa: F401
    import dsagent.tools.quality  # noqa: F401

    expected = {
        "profile_dataset",
        "detect_task_type",
        "suggest_targets",
        "target_distribution",
        "association_with_target",
        "duplicates",
        "constant_and_near_constant",
        "id_like_columns",
        "high_cardinality",
        "outliers",
        "type_inconsistencies",
        "single_feature_leakage_screen",
        "temporal_leakage_check",
        "target_proxy_names",
        "histogram",
        "bar_top_k",
        "missingness_matrix",
        "correlation_heatmap",
        "target_distribution_chart",
    }
    assert expected <= set(TOOL_REGISTRY)
    assert all(TOOL_REGISTRY[t].description.strip() for t in expected)
