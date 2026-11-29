"""Shared fixtures. No network and no LLM anywhere in these tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.evals.benchmarks import Manifest, generate_all


@pytest.fixture(scope="session")
def bench_dir(tmp_path_factory) -> Path:
    """All benchmark datasets, generated once per test session into a temp dir."""
    d = tmp_path_factory.mktemp("benchmarks")
    generate_all(d)
    return d


@pytest.fixture(scope="session")
def manifest(bench_dir) -> Manifest:
    from dsagent.evals.benchmarks import load_manifest

    return load_manifest(bench_dir)


def small_frame(n: int = 400, seed: int = 0) -> pl.DataFrame:
    """Tiny binary-classification frame with a numeric, a categorical and a boolean feature."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=1.0, size=n) > 0).astype(int)
    return pl.DataFrame(
        {
            "x": x.round(4),
            "cat": rng.choice(["a", "b", "c"], n).tolist(),
            "flag": (rng.random(n) < 0.5).tolist(),
            "y": y,
        }
    )


@pytest.fixture
def small_csv(tmp_path) -> Path:
    p = tmp_path / "small.csv"
    small_frame().write_csv(p)
    return p


@pytest.fixture
def runs_root(tmp_path) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def small_run(small_csv, runs_root):
    """A real run (loaded + split) over the small frame."""
    return create_run(small_csv, goal="predict y", target="y", runs_root=runs_root, run_id="t-small")


@pytest.fixture
def train_ctx() -> ToolContext:
    """In-memory train-scope context (nothing is persisted)."""
    return ToolContext.from_frame(small_frame(), target="y", task_type="binary")


@pytest.fixture(scope="session")
def bench_runs(bench_dir, tmp_path_factory):
    """Factory ``get(name) -> ToolContext`` over the TRAIN split of a benchmark run (once per session).

    The returned context is shared, so only use it for read-mostly work; tests that flip state (final
    evaluation) must create their own run.
    """
    from dsagent.evals.benchmarks import load_manifest

    root = tmp_path_factory.mktemp("bench1b")
    manifest = load_manifest(bench_dir)
    made: dict[str, ToolContext] = {}

    def get(name: str) -> ToolContext:
        if name not in made:
            spec = manifest.get(name)
            state = create_run(
                bench_dir / spec.file,
                goal=f"phase 1b {name}",
                target=spec.target,
                time_column=spec.time_column,
                runs_root=root,
                run_id=f"b1b-{name}",
            )
            made[name] = ToolContext.from_run(state, root, agent="test")
        return made[name]

    return get


@pytest.fixture
def run_ctx(small_run, runs_root) -> ToolContext:
    """A context over a real run's train split (needed by final evaluation, which reads the test split)."""
    return ToolContext.from_run(small_run, runs_root, agent="test")
