"""RunState: the single shared memory of a run (ARCHITECTURE.md section 4).

All models are Pydantic v2 with ``extra="forbid"``. Only tools write numbers into it.
Persistence: ``runs/<run_id>/state.json`` (``save_state`` / ``load_state``).

Deviation from the sketch: ``llm_usage`` is a plain dict (``UsageSummary.model_dump()``) so that
``dsagent.core`` never imports ``dsagent.llm`` (core must not depend on the LLM layer).
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dsagent.core.config import OrchestratorConfig, RunLimits
from dsagent.core.paths import RunPaths

Severity = Literal["info", "low", "medium", "high", "critical"]
SEVERITY_ORDER: dict[str, int] = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
SemanticType = Literal["numeric", "categorical", "boolean", "datetime", "text", "id_like", "unknown"]
TaskType = Literal["binary", "multiclass", "regression", "clustering"]


def utcnow() -> datetime:
    return datetime.now(UTC)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnMeta(_Model):
    name: str
    dtype: str  # polars dtype string
    semantic_type: SemanticType
    n_missing: int
    n_unique: int  # distinct non-null values


class SplitInfo(_Model):
    strategy: Literal["stratified", "random", "time"]
    test_size: float
    seed: int
    n_train: int
    n_test: int
    train_sha256: str
    test_sha256: str
    created_at: datetime
    final_eval_done: bool = False  # flipped exactly once, when the held-out test split is read


class ColumnCoercion(_Model):
    """How ``core.loading`` repaired one text column at upload (numbers stored as text, mixed date formats).
    Recorded so new data scored later is converted exactly the same way (never re-guessed)."""

    column: str
    kind: Literal["numeric", "datetime"]
    formats: list[str] = Field(
        default_factory=list
    )  # datetime: strptime formats tried in order ("iso" = ISO)
    n_converted: int = 0  # non-missing values that parsed
    n_unparsed: int = 0  # non-missing values that did not parse (became missing)
    examples: list[str] = Field(default_factory=list)  # up to 3 raw values, for the warning shown to the user
    unparsed_examples: list[str] = Field(default_factory=list)  # up to 3 values that did not parse


class DatasetMeta(_Model):
    dataset_id: str
    filename: str
    sha256: str
    n_rows_original: int
    n_rows_used: int
    n_cols: int
    sampled: bool
    columns: list[ColumnMeta]
    target: str | None = None
    task_type: TaskType | None = None
    time_column: str | None = None
    split: SplitInfo | None = None
    coercions: list[ColumnCoercion] = Field(default_factory=list)  # text columns repaired at upload
    na_tokens_replaced: dict[str, int] = Field(default_factory=dict)  # column -> blank/"N/A"/"?" cells nulled
    # clustering only: hash of the saved frame. There is no target, so no held-out split: every row is used.
    unsplit_sha256: str | None = None


class GoalTarget(_Model):
    """A user-stated performance target parsed from the goal text by code (``core.goals``), never by an LLM,
    e.g. "keep recall above 70%" -> ``GoalTarget(metric="recall", min_value=0.7)``."""

    kind: Literal["metric_target"] = "metric_target"
    metric: Literal["recall", "precision", "f1"]
    min_value: float = Field(gt=0, le=1)  # a fraction, also when the user wrote a percentage
    text: str  # the phrase of the goal it was parsed from

    def label(self) -> str:
        """``Recall ≥ 70%`` / ``F1 ≥ 0.60``."""
        if self.metric == "f1":
            return f"F1 ≥ {self.min_value:.2f}"
        return f"{self.metric.capitalize()} ≥ {self.min_value:.0%}"


class UserGoal(_Model):
    text: str
    target: str | None = None
    metric: str | None = None  # must be in the core.metrics registry for the task type
    # free-text constraints ("interpretable model") and targets parsed from the goal text by code
    constraints: list[GoalTarget | str] = Field(default_factory=list)

    def targets(self) -> list[GoalTarget]:
        return [c for c in self.constraints if isinstance(c, GoalTarget)]


class StepKind(StrEnum):
    profile = "profile"
    quality = "quality"
    features = "features"
    cluster = "cluster"  # clustering runs only: choose k, fit, profile
    modeling = "modeling"
    tuning = "tuning"
    explain = "explain"
    critique = "critique"
    final_evaluation = "final_evaluation"
    report = "report"


class PlanStep(_Model):
    id: str
    kind: StepKind
    agent: str
    depends_on: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "done", "failed", "skipped", "reopened"] = "pending"
    attempts: int = 0
    rationale: str = ""


class Plan(_Model):
    version: int = 1
    steps: list[PlanStep]
    questions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvidenceRef(_Model):
    output_id: str  # ToolCallRecord.output_id
    field: str  # JSON path within that output


class Finding(_Model):
    id: str
    agent: str
    category: Literal["profile", "quality", "leakage", "feature", "model", "tuning", "explain", "critique"]
    severity: Severity
    title: str
    detail: str  # prose; numbers appear only as {{ref:<output_id>.<field>}} placeholders
    columns: list[str] = Field(default_factory=list)  # dataset columns the finding is about
    evidence: list[EvidenceRef] = Field(default_factory=list)


class Decision(_Model):
    """A choice the Principal makes after reading findings (e.g. exclude a leaky column from modeling)."""

    id: str
    agent: str = "principal"  # "principal", or "policy" for a deterministic exclusion made by code
    # ``override_keep``: the only way to keep a column that policy excluded (leakage found by a tool,
    # identifier, constant). It needs a rationale and is highlighted in the report.
    action: Literal["exclude_column", "keep_column", "override_keep", "note"]
    column: str | None = None
    rationale: str  # prose; numbers appear only as {{ref:...}} placeholders
    finding_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    auto_approved: bool = False
    status: Literal["approved", "pending_approval", "rejected"] = "pending_approval"


class ReviewAction(_Model):
    """A person's answer to one proposed Decision during the human review (Phase 6)."""

    decision_id: str
    action: Literal["approve", "override"]
    reason: str = ""  # required when overriding a policy exclusion


class HumanReview(_Model):
    """The pause after the Principal's review: a person approves or overrides the proposed Decisions."""

    status: Literal["pending", "approved"] = "pending"
    requested_at: datetime
    resolved_at: datetime | None = None
    decision_ids: list[str] = Field(default_factory=list)  # the decisions that were shown
    actions: list[ReviewAction] = Field(default_factory=list)


class RunWarning(_Model):
    code: str  # e.g. "SAMPLED_ROWS", "LLM_FALLBACK"
    message: str
    source: str  # tool or component name


class Experiment(_Model):
    id: str
    model_family: Literal["dummy", "linear", "random_forest", "hist_gb", "lightgbm", "xgboost", "catboost"]
    params: dict[str, Any]
    feature_spec_id: str
    cv: dict[str, Any]  # scheme, folds, seed
    metrics: dict[str, float]  # CV mean, from tool output only
    metrics_std: dict[str, float]
    fit_seconds: float
    output_id: str
    mlflow_run_id: str | None = None
    ref: str | None = None  # CV-result reference used by explain / final evaluation (train_cv: the output id)
    selected: bool = False  # the model carried forward (best by CV, one-standard-error rule)


class SegmentName(_Model):
    """The Explainer's plain-language name for one cluster. Numbers in ``description`` are placeholders."""

    cluster: int
    name: str
    description: str
    evidence: list[EvidenceRef] = Field(default_factory=list)


class ClusteringResult(_Model):
    """What the clustering step decided, copied from ``recommend_k`` (never from LLM text)."""

    meaningful: bool  # False: no meaningful cluster structure was found
    k: int | None = None
    algorithm: Literal["kmeans", "gmm"] | None = None
    choose_k_output_id: str
    recommend_output_id: str
    preprocess_output_id: str
    profile_output_id: str | None = None
    hdbscan_output_id: str | None = None


class Reopen(_Model):
    """One step the Critic sent back, with the reason (bounded by ``limits.agents.max_reopens``)."""

    step_id: str
    kind: StepKind
    reason: str
    evidence: list[EvidenceRef] = Field(default_factory=list)  # what the Critic cited for the reopen
    tool_call_index: int = (
        0  # len(state.tool_calls) when it happened: evidence after it is the "current pass"
    )


class Artifact(_Model):
    id: str
    kind: Literal["chart", "table", "model", "report", "feature_spec", "optuna_study"]
    path: str  # relative to runs/<run_id>/
    mime: str
    produced_by: str  # tool name
    output_id: str | None = None


class ToolCallRecord(_Model):
    output_id: str
    tool: str
    agent: str | None = None
    input_hash: str
    started_at: datetime
    seconds: float
    ok: bool
    error: str | None = None


class PlaybookLoad(_Model):
    """A situational playbook the orchestrator selected for an agent (or an agent asked to read), and why."""

    name: str
    agent: str
    step: str = ""  # plan step id (or "plan" / "review")
    via: Literal["trigger", "agent_read"] = "trigger"
    injected: bool = True  # False: it fired but the text did not reach a model (see ``note``)
    trigger: str = ""
    reasons: list[str] = Field(default_factory=list)  # what made the trigger true, in words
    evidence: list[EvidenceRef] = Field(default_factory=list)  # the tool-output fields behind the reasons
    tokens: int = 0
    note: str = ""


class Recovery(_Model):
    """Something went wrong and the orchestrator handled it: shown in the trace, timeline and report."""

    kind: Literal["retry", "fallback", "skip", "stop", "profile_switch"]
    step: str  # step key: "features", "tuning", ... ("llm" calls keep the step that was running)
    step_id: str = ""
    agent: str = ""
    action: str  # what was done, in plain words
    reason: str  # why
    ok: bool = True  # False: this fallback was tried and failed too
    at: datetime = Field(default_factory=utcnow)


class RunState(_Model):
    run_id: str
    created_at: datetime
    dataset: DatasetMeta
    goal: UserGoal
    plan: Plan | None = None
    findings: list[Finding] = Field(default_factory=list)
    warnings: list[RunWarning] = Field(default_factory=list)
    experiments: list[Experiment] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    mode: Literal["agents", "autopilot"] = "agents"  # autopilot: a fixed recipe, no LLM, template prose
    auto_approve: bool = True  # Principal decisions take effect immediately (False: they wait for approval)
    review_decisions: bool = False  # pause after the Principal's review for a person to approve / override
    human_review: HumanReview | None = None
    reviewed_steps: list[str] = Field(default_factory=list)  # plan step ids the Principal has reviewed
    graph_steps: int = 0  # graph nodes executed so far (budget)
    stop_reason: str | None = None  # why the graph stopped (set by the graph)
    best_experiment_id: str | None = None
    feature_spec: dict[str, Any] | None = None  # the chosen FeatureSpec (JSON); core never imports tools
    critic_signoff: bool = False
    clustering: ClusteringResult | None = None
    segments: list[SegmentName] = Field(default_factory=list)
    parent_run_id: str | None = None  # set on a what-if child run; the parent is never modified
    whatif: str | None = None  # plain-words description of the change a child run makes
    reopens: list[Reopen] = Field(default_factory=list)  # steps the Critic sent back (max_reopens)
    playbooks: list[PlaybookLoad] = Field(default_factory=list)
    recoveries: list[Recovery] = Field(default_factory=list)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)  # snapshot of the policies
    llm_usage: dict[str, Any] | None = None  # UsageSummary.model_dump() from dsagent.llm
    limits: RunLimits

    @property
    def is_clustering(self) -> bool:
        return self.dataset.task_type == "clustering"

    def pass_start(self) -> int:
        """Index in ``tool_calls`` where the current model-building pass begins: 0, or just after the Critic's
        last reopen of ``features`` or ``modeling`` (the steps that redo the model comparison and tuning).
        Modeling and tuning work before that point is superseded; tuning budgets, and the tuning evidence
        shown in the report, count only the current pass. Reopening ``explain`` does not redo any modeling."""
        redo = [r for r in self.reopens if r.kind in (StepKind.features, StepKind.cluster, StepKind.modeling)]
        return redo[-1].tool_call_index if redo else 0

    def excluded_columns(self) -> list[str]:
        """Columns excluded from modeling by APPROVED decisions (a later keep decision overrides).

        A column that POLICY excluded (``agent == "policy"``) can only be brought back by an explicit
        ``override_keep``; a plain ``keep_column`` on it has no effect."""
        policy = {
            d.column
            for d in self.decisions
            if d.agent == "policy" and d.action == "exclude_column" and d.status == "approved" and d.column
        }
        out: dict[str, bool] = {}
        for dec in self.decisions:
            if dec.status != "approved" or not dec.column:
                continue
            if dec.action == "exclude_column":
                out[dec.column] = True
            elif dec.action == "override_keep" or (dec.action == "keep_column" and dec.column not in policy):
                out[dec.column] = False
        return [c for c, ex in out.items() if ex]

    def policy_excluded_columns(self) -> list[str]:
        """Columns excluded by deterministic policy (whether or not a later override kept them)."""
        return list(
            dict.fromkeys(
                d.column
                for d in self.decisions
                if d.agent == "policy" and d.action == "exclude_column" and d.column
            )
        )

    def overridden_columns(self) -> list[str]:
        """Policy-excluded columns the Principal kept with an approved ``override_keep``."""
        kept = {
            d.column
            for d in self.decisions
            if d.action == "override_keep" and d.status == "approved" and d.column
        }
        return [c for c in self.policy_excluded_columns() if c in kept]

    def view_for(self, agent: str) -> dict[str, Any]:
        """Compact, role-specific JSON for prompts. Never contains rows, hashes or test-split data."""
        d = self.dataset
        max_cols = 60  # keep prompts small on wide data
        view: dict[str, Any] = {
            "agent": agent,
            "goal": self.goal.model_dump(exclude_none=True),
            "dataset": {
                "rows": d.n_rows_used,
                "cols": d.n_cols,
                "sampled": d.sampled,
                "target": d.target,
                "task_type": d.task_type,
                "time_column": d.time_column,
                "columns": [
                    {"name": c.name, "type": c.semantic_type, "missing": c.n_missing, "unique": c.n_unique}
                    for c in d.columns[:max_cols]
                ],
                "columns_not_shown": max(0, len(d.columns) - max_cols),
                "split": (
                    {"strategy": d.split.strategy, "n_train": d.split.n_train, "n_test": d.split.n_test}
                    if d.split
                    else None
                ),
            },
            "plan": (
                [{"id": s.id, "kind": s.kind.value, "status": s.status} for s in self.plan.steps]
                if self.plan
                else None
            ),
            "findings": [
                {
                    "id": f.id,
                    "severity": f.severity,
                    "title": f.title,
                    "category": f.category,
                    **({"columns": f.columns} if f.columns else {}),
                }
                for f in self.findings
            ],
            "decisions": [
                {"id": x.id, "action": x.action, "column": x.column, "status": x.status}
                for x in self.decisions
            ],
            "excluded_columns": self.excluded_columns(),
            "warnings": [{"code": w.code, "message": w.message} for w in self.warnings],
            "experiments": [
                {"id": e.id, "family": e.model_family, "metrics": e.metrics} for e in self.experiments[-5:]
            ],
        }
        return view


def new_run_id() -> str:
    """Sortable, unique run id: ``YYYYmmdd-HHMMSS-<6 hex>``."""
    return f"{utcnow():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def save_state(state: RunState, runs_root: str | Path | None = None) -> Path:
    """Atomically write ``runs/<run_id>/state.json``."""
    paths = RunPaths.for_run(state.run_id, runs_root).ensure()
    tmp = paths.state_json.with_suffix(".json.tmp")
    tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    for attempt in range(40):
        try:
            os.replace(tmp, paths.state_json)
            break
        except PermissionError:
            # Windows: a reader (e.g. a UI polling the run) has the file open for a moment; retry briefly
            if attempt == 39:
                raise
            time.sleep(0.05)
    return paths.state_json


def load_state(run_id: str, runs_root: str | Path | None = None) -> RunState:
    """Read ``runs/<run_id>/state.json`` back into a validated RunState."""
    paths = RunPaths.for_run(run_id, runs_root)
    return RunState.model_validate_json(paths.state_json.read_text(encoding="utf-8"))
