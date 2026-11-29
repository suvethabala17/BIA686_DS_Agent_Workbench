"""Filesystem layout of one run: ``runs/<run_id>/{state.json,data/,outputs/,artifacts/}``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dsagent.core.config import default_runs_root


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    root: Path

    @classmethod
    def for_run(cls, run_id: str, runs_root: str | Path | None = None) -> RunPaths:
        return cls(run_id=run_id, root=Path(runs_root) if runs_root else default_runs_root())

    @property
    def dir(self) -> Path:
        return self.root / self.run_id

    @property
    def state_json(self) -> Path:
        return self.dir / "state.json"

    @property
    def trace_jsonl(self) -> Path:
        return self.dir / "trace.jsonl"

    @property
    def data_dir(self) -> Path:
        return self.dir / "data"

    @property
    def train_parquet(self) -> Path:
        return self.data_dir / "train.parquet"

    @property
    def test_parquet(self) -> Path:
        return self.data_dir / "test.parquet"

    @property
    def outputs_dir(self) -> Path:
        return self.dir / "outputs"

    @property
    def artifacts_dir(self) -> Path:
        return self.dir / "artifacts"

    def ensure(self) -> RunPaths:
        for d in (self.dir, self.data_dir, self.outputs_dir, self.artifacts_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self
