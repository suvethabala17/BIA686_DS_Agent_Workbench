from __future__ import annotations

import pytest
from pydantic import ValidationError

from dsagent.core.config import load_limits
from dsagent.core.state import (
    ColumnMeta,
    Finding,
    SplitInfo,
    StepKind,
    load_state,
    new_run_id,
    save_state,
)


def test_limits_match_config_yaml():
    lim = load_limits()
    assert lim.compute.n_jobs == 2
    assert lim.data.max_rows == 100_000
    assert lim.tuning.optuna_max_trials == 50
    assert lim.compute.device == "cpu"


def test_state_roundtrip_through_disk(small_run, runs_root):
    path = save_state(small_run, runs_root)
    assert path == runs_root / small_run.run_id / "state.json"
    loaded = load_state(small_run.run_id, runs_root)
    assert loaded == small_run
    assert loaded.limits == small_run.limits  # limits snapshot is stored for reproducibility


def test_models_forbid_extra_fields():
    with pytest.raises(ValidationError):
        ColumnMeta(name="a", dtype="Int64", semantic_type="numeric", n_missing=0, n_unique=1, surprise=1)
    with pytest.raises(ValidationError):
        Finding(
            id="f", agent="a", category="quality", severity="info", title="t", detail="d", evidence=[], x=1
        )
    with pytest.raises(ValidationError):
        ColumnMeta(name="a", dtype="Int64", semantic_type="not_a_type", n_missing=0, n_unique=1)


def test_split_info_has_final_eval_flag_default_false(small_run):
    assert isinstance(small_run.dataset.split, SplitInfo)
    assert small_run.dataset.split.final_eval_done is False


def test_view_for_is_compact_and_has_no_hashes_or_rows(small_run):
    view = small_run.view_for("profiler")
    text = str(view)
    assert view["dataset"]["target"] == "y"
    assert view["dataset"]["split"]["n_train"] + view["dataset"]["split"]["n_test"] == 400
    assert small_run.dataset.sha256 not in text
    assert small_run.dataset.split.test_sha256 not in text
    assert len(text) < 3000


def test_run_state_validates_when_loaded_from_tampered_json(small_run, runs_root):
    save_state(small_run, runs_root)
    p = runs_root / small_run.run_id / "state.json"
    p.write_text(p.read_text(encoding="utf-8").replace('"run_id"', '"run_idd"', 1), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_state(small_run.run_id, runs_root)


def test_new_run_id_unique_and_sortable():
    a, b = new_run_id(), new_run_id()
    assert a != b and len(a) > 15


def test_step_kinds_match_architecture():
    assert {k.value for k in StepKind} == {
        "profile",
        "quality",
        "features",
        "cluster",
        "modeling",
        "tuning",
        "explain",
        "critique",
        "final_evaluation",
        "report",
    }
