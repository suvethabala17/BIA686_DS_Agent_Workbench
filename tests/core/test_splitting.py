"""Split creation and the held-out guard. The guard tests are the point of this file."""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import pytest

from dsagent.core.config import load_limits
from dsagent.core.context import ToolContext
from dsagent.core.loading import load_dataset
from dsagent.core.run import create_run
from dsagent.core.splitting import (
    HeldOutAccessError,
    SplitError,
    create_split,
    current_step,
    load_test_for_final_eval,
    load_train,
    step_scope,
)
from dsagent.core.state import RunState, StepKind, UserGoal, load_state, utcnow


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- creation ---------------------------------------------------------------------------------------
def test_stratified_split_preserves_class_share_and_records_hashes(small_run, runs_root):
    sp = small_run.dataset.split
    assert sp.strategy == "stratified" and sp.n_train + sp.n_test == 400 and sp.n_test == 80
    d = runs_root / small_run.run_id / "data"
    assert sp.train_sha256 == _sha(d / "train.parquet") and sp.test_sha256 == _sha(d / "test.parquet")
    tr, te = pl.read_parquet(d / "train.parquet"), pl.read_parquet(d / "test.parquet")
    assert abs(tr["y"].mean() - te["y"].mean()) < 0.02
    assert tr.height == sp.n_train and te.height == sp.n_test


def test_split_is_deterministic(small_csv, tmp_path):
    a = create_run(small_csv, goal="g", target="y", runs_root=tmp_path / "a", run_id="r")
    b = create_run(small_csv, goal="g", target="y", runs_root=tmp_path / "b", run_id="r")
    assert a.dataset.split.train_sha256 == b.dataset.split.train_sha256
    assert a.dataset.split.test_sha256 == b.dataset.split.test_sha256


def test_split_is_created_only_once(small_run, small_csv, runs_root):
    df = load_dataset(small_csv, target="y").df
    with pytest.raises(SplitError, match="exactly once"):
        create_split(small_run, df, runs_root=runs_root)


def test_time_split_puts_latest_rows_in_test(tmp_path):
    n = 200
    rng = np.random.default_rng(0)
    order = rng.permutation(n)  # shuffled on disk
    p = tmp_path / "t.csv"
    days = [f"2023-{1 + (i // 28) % 12:02d}-{1 + i % 28:02d}" for i in range(n)]
    pl.DataFrame(
        {"when": [days[i] for i in order], "x": rng.normal(size=n), "y": (rng.random(n) < 0.4).astype(int)}
    ).write_csv(p)
    state = create_run(p, goal="g", target="y", time_column="when", runs_root=tmp_path / "runs", run_id="t")
    d = tmp_path / "runs" / "t" / "data"
    tr, te = pl.read_parquet(d / "train.parquet"), pl.read_parquet(d / "test.parquet")
    assert state.dataset.split.strategy == "time"
    assert tr["when"].max() <= te["when"].min()  # no future rows in train
    assert te.height == 40


def test_null_target_rows_are_dropped_with_warning(tmp_path):
    p = tmp_path / "n.csv"
    df = pl.DataFrame({"x": list(range(100)), "y": [0, 1] * 45 + [None] * 10})
    df.write_csv(p)
    state = create_run(p, goal="g", target="y", runs_root=tmp_path / "r", run_id="n")
    assert state.dataset.split.n_train + state.dataset.split.n_test == 90
    assert "NULL_TARGET_ROWS_DROPPED" in [w.code for w in state.warnings]


def test_stratify_falls_back_to_random_when_a_class_is_tiny(tmp_path):
    p = tmp_path / "f.csv"
    pl.DataFrame({"x": list(range(60)), "y": ["a"] * 58 + ["b", "c"]}).write_csv(p)
    state = create_run(p, goal="g", target="y", runs_root=tmp_path / "r", run_id="f")
    assert state.dataset.split.strategy == "random"
    assert "STRATIFY_FALLBACK" in [w.code for w in state.warnings]


def test_split_requires_target(small_csv, runs_root):
    res = load_dataset(small_csv)
    state = RunState(
        run_id="nt", created_at=utcnow(), dataset=res.dataset, goal=UserGoal(text="x"), limits=load_limits()
    )
    with pytest.raises(SplitError, match="target"):
        create_split(state, res.df, runs_root=runs_root)


# ---- the held-out guard -----------------------------------------------------------------------------
def test_guard_raises_outside_any_step(small_run, runs_root):
    assert current_step() is None
    with pytest.raises(HeldOutAccessError, match="final_evaluation"):
        load_test_for_final_eval(small_run, runs_root)
    assert small_run.dataset.split.final_eval_done is False  # a refused call must not consume the one use


@pytest.mark.parametrize("kind", [k for k in StepKind if k is not StepKind.final_evaluation])
def test_guard_raises_in_every_other_step(small_run, runs_root, kind):
    with step_scope(kind), pytest.raises(HeldOutAccessError):
        load_test_for_final_eval(small_run, runs_root)


def test_guard_allows_exactly_one_read_in_final_evaluation(small_run, runs_root):
    with step_scope(StepKind.final_evaluation):
        test = load_test_for_final_eval(small_run, runs_root)
        assert test.height == small_run.dataset.split.n_test
        assert small_run.dataset.split.final_eval_done is True
        with pytest.raises(HeldOutAccessError, match="already used"):
            load_test_for_final_eval(small_run, runs_root)


def test_one_use_survives_a_restart(small_run, runs_root):
    with step_scope(StepKind.final_evaluation):
        load_test_for_final_eval(small_run, runs_root)
    fresh = load_state(small_run.run_id, runs_root)  # new process / new object
    assert fresh.dataset.split.final_eval_done is True
    with step_scope(StepKind.final_evaluation), pytest.raises(HeldOutAccessError, match="already used"):
        load_test_for_final_eval(fresh, runs_root)


def test_step_scope_is_restored_after_exit(small_run, runs_root):
    with step_scope(StepKind.final_evaluation):
        assert current_step() is StepKind.final_evaluation
    assert current_step() is None
    with pytest.raises(HeldOutAccessError):
        load_test_for_final_eval(small_run, runs_root)


def test_guard_detects_a_modified_test_file(small_run, runs_root):
    p = runs_root / small_run.run_id / "data" / "test.parquet"
    pl.read_parquet(p).head(5).write_parquet(p)
    with step_scope(StepKind.final_evaluation), pytest.raises(HeldOutAccessError, match="modified"):
        load_test_for_final_eval(small_run, runs_root)


def test_tool_context_only_ever_contains_train_rows(small_run, runs_root):
    ctx = ToolContext.from_run(small_run, runs_root)
    assert ctx.scope == "train" and ctx.df.height == small_run.dataset.split.n_train
    train = load_train(small_run, runs_root)
    assert ctx.df.equals(train)
    test = pl.read_parquet(runs_root / small_run.run_id / "data" / "test.parquet")
    # rows of small_frame are unique (continuous x), so no test row may appear in the context's frame
    assert ctx.df.join(test, on=ctx.df.columns, how="inner").height == 0


def test_load_train_refuses_a_modified_train_file(small_run, runs_root):
    p = runs_root / small_run.run_id / "data" / "train.parquet"
    pl.read_parquet(p).head(5).write_parquet(p)
    with pytest.raises(SplitError, match="hash"):
        load_train(small_run, runs_root)
