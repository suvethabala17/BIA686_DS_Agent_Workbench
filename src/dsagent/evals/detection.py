"""Score the quality/leakage tools against a benchmark's ground-truth manifest.

``evaluate_benchmark`` runs the real pipeline (load -> split -> tools on TRAIN) and returns,
per planted problem
and expected detector, whether it was caught; plus any "critical" issue raised on a column
that was not planted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from dsagent.core.context import ToolContext
from dsagent.core.run import create_run
from dsagent.core.state import RunState
from dsagent.evals.benchmarks import BenchmarkSpec, DetectorExpectation, PlantedProblem
from dsagent.tools import profiling as P
from dsagent.tools import quality as Q
from dsagent.tools.common import Issue, IssueOutput, severity_at_least


@dataclass
class Detection:
    problem: PlantedProblem
    expectation: DetectorExpectation
    caught: bool
    matched: Issue | None = None


@dataclass
class BenchmarkResult:
    spec: BenchmarkSpec
    state: RunState
    outputs: dict[str, IssueOutput]
    detections: list[Detection] = field(default_factory=list)
    unexpected_criticals: list[tuple[str, Issue]] = field(default_factory=list)

    @property
    def all_caught(self) -> bool:
        return all(d.caught for d in self.detections)

    @property
    def criticals(self) -> list[tuple[str, Issue]]:
        return [(t, i) for t, o in self.outputs.items() for i in o.issues if i.severity == "critical"]


def run_issue_tools(ctx: ToolContext) -> dict[str, IssueOutput]:
    """Run every issue-reporting tool (quality, leakage, target distribution) on the context's train data."""
    t = ctx.target
    return {
        "target_distribution": P.target_distribution(ctx, P.TargetDistributionInput()),
        "duplicates": Q.duplicates(ctx, Q.DuplicatesInput()),
        "constant_and_near_constant": Q.constant_and_near_constant(ctx, Q.ConstantInput()),
        "id_like_columns": Q.id_like_columns(ctx, Q.IdLikeInput()),
        "high_cardinality": Q.high_cardinality(ctx, Q.HighCardInput()),
        "outliers": Q.outliers(ctx, Q.OutliersInput()),
        "type_inconsistencies": Q.type_inconsistencies(ctx, Q.TypeInconsistenciesInput()),
        "single_feature_leakage_screen": Q.single_feature_leakage_screen(ctx, Q.LeakageScreenInput(target=t)),
        "temporal_leakage_check": Q.temporal_leakage_check(ctx, Q.TemporalInput(target=t)),
        "target_proxy_names": Q.target_proxy_names(ctx, Q.ProxyNamesInput(target=t)),
    }


def find_match(out: IssueOutput, exp: DetectorExpectation) -> Issue | None:
    for issue in out.issues:
        if not severity_at_least(issue.severity, exp.min_severity):
            continue
        if not exp.columns or set(exp.columns) & set(issue.columns):
            return issue
    return None


def score(
    spec: BenchmarkSpec, outputs: dict[str, IssueOutput]
) -> tuple[list[Detection], list[tuple[str, Issue]]]:
    detections = []
    for prob in spec.planted:
        for exp in prob.detected_by:
            hit = find_match(outputs[exp.tool], exp) if exp.tool in outputs else None
            detections.append(Detection(prob, exp, hit is not None, hit))
    planted_cols = {c for p in spec.planted for c in p.columns}
    unexpected = [
        (tool, i)
        for tool, o in outputs.items()
        for i in o.issues
        if i.severity == "critical" and not (set(i.columns) & planted_cols)
    ]
    return detections, unexpected


def evaluate_benchmark(spec: BenchmarkSpec, data_dir: str | Path, runs_root: str | Path) -> BenchmarkResult:
    """Full pipeline on one benchmark: create_run (load + split) -> ToolContext on train -> tools -> score."""
    state = create_run(
        Path(data_dir) / spec.file,
        goal=f"Benchmark {spec.name}",
        target=spec.target,
        time_column=spec.time_column,
        runs_root=runs_root,
        run_id=f"bench-{spec.name}",
    )
    ctx = ToolContext.from_run(state, runs_root, agent="eval")
    outputs = run_issue_tools(ctx)
    detections, unexpected = score(spec, outputs)
    return BenchmarkResult(spec, state, outputs, detections, unexpected)
