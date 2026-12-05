"""The Chat agent's tools (Phase 9): typed, deterministic, no LLM.

- ``inspect_dataset``: schema of the data being discussed (names, types, missing, distinct; never rows).
- ``start_run``: start an analysis run, once the target (or "no target") is confirmed by the user's own words.
- ``get_run_status``: where a run stands and the facts that may be quoted, each with its placeholder.
- ``explain_finding``: one finding with the values its evidence points at.
- ``compare_runs``: a run and its what-if child side by side (same folds, paired differences).
- ``what_if``: re-run the modeling (or clustering) steps with columns dropped / added back, another metric or
  another decision threshold, as a NEW child run. The parent is never modified.

Guardrails enforced here, whatever the language model asks: a column excluded by POLICY cannot be added back
(only the human review's typed override can do that); the target is never a feature; nothing here reads a
held-out test split (a child run does not even get a copy of it).

The tools receive a ``ChatEnv`` in ``ctx.cache["chat_env"]``; starting runs goes through its ``backend`` (the
service layer), so the tools stay testable with a fake one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.goals import wants_clustering
from dsagent.core.metrics import get_metric
from dsagent.core.outputs import ToolInput, ToolOutput, finite, load_output, tool
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefError, RefResolver, format_with
from dsagent.core.splitting import load_train
from dsagent.core.state import DatasetMeta, Experiment, RunState, load_state
from dsagent.tools.common import Row

CHAT_ENV = "chat_env"
MAX_FACTS = 40
POLICY_MESSAGE = (
    "'{column}' was excluded by the leakage / identifier policy from tool evidence. "
    "The chat cannot bring it back: "
    "start a run with 'review decisions' and override it there with a written reason."
)


class WhatIfChange(ToolInput):
    """One requested change to a finished run."""

    drop_columns: list[str] = Field(default_factory=list, description="Columns to leave out.")
    add_columns: list[str] = Field(default_factory=list, description="Excluded columns to use again.")
    metric: str | None = Field(None, description="Another primary metric.")
    target_recall: float | None = Field(None, gt=0, le=1, description="A recall to reach, as a fraction.")
    target_precision: float | None = Field(
        None, gt=0, le=1, description="A precision to reach, as a fraction."
    )
    threshold: float | None = Field(None, ge=0, le=1, description="Report scores at this decision threshold.")

    def describe(self) -> str:
        parts = []
        if self.drop_columns:
            parts.append("without " + ", ".join(self.drop_columns))
        if self.add_columns:
            parts.append("with " + ", ".join(self.add_columns) + " used again")
        if self.metric:
            parts.append(f"scored by {self.metric}")
        if self.target_recall is not None:
            parts.append(f"aiming at recall {self.target_recall:.0%}")
        if self.target_precision is not None:
            parts.append(f"aiming at precision {self.target_precision:.0%}")
        if self.threshold is not None:
            parts.append(f"at decision threshold {self.threshold:.2f}")
        return ", ".join(parts)

    @property
    def empty(self) -> bool:
        return not self.describe()

    @property
    def only_threshold(self) -> bool:
        return not (self.drop_columns or self.add_columns or self.metric)


class ChatBackend(Protocol):
    def start_run(self, *, goal: str, target: str | None, task: str, metric: str | None) -> str: ...

    def start_what_if(self, parent_run_id: str, change: WhatIfChange) -> str: ...


@dataclass
class ChatEnv:
    runs_root: Path
    run_id: str | None = None  # the run being discussed (None before any run)
    dataset: DatasetMeta | None = None
    user_messages: list[str] = field(default_factory=list)  # oldest first, including the current one
    last_assistant: str = ""  # the assistant's previous message
    backend: ChatBackend | None = None
    actions: list[dict[str, Any]] = field(default_factory=list)  # runs started during this turn


def env_of(ctx: ToolContext) -> ChatEnv:
    env = ctx.cache.get(CHAT_ENV)
    if env is None:
        raise RuntimeError("This tool only works inside a chat session.")
    return env


def read_run(env: ChatEnv, run_id: str | None) -> tuple[RunState, RunPaths]:
    rid = run_id or env.run_id
    if rid is None:
        raise ValueError("There is no run yet: start one first.")
    if rid != Path(rid).name:
        raise ValueError("bad run id")
    paths = RunPaths.for_run(rid, env.runs_root)
    if not paths.state_json.exists():
        raise ValueError(f"No run {rid!r} (or it has not saved anything yet).")
    return load_state(rid, env.runs_root), paths


def run_condition(state: RunState, paths: RunPaths) -> str:
    """running | awaiting_review | finished | stopped | failed, from the saved files."""
    status: dict[str, Any] = {}
    f = paths.dir / "status.json"
    if f.exists():
        try:
            status = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            status = {}
    s = status.get("state")
    if s in ("running", "awaiting_review", "failed"):
        return s
    if (paths.dir / "report.html").exists() or (state.parent_run_id and state.stop_reason):
        return "finished"
    return "stopped" if state.stop_reason else "running"


# ======================================================================================================
# facts: what may be quoted about a run
# ======================================================================================================
@dataclass(frozen=True)
class FactRef:
    label: str
    output_id: str
    path: str
    fmt: str | None
    value: Any

    @property
    def ref(self) -> str:
        return "{{ref:" + f"{self.output_id}.{self.path}" + (f"|{self.fmt}" if self.fmt else "") + "}}"


def _last_output(state: RunState, paths: RunPaths, tool_name: str, where=None) -> tuple[str, dict] | None:
    for r in reversed(state.tool_calls):
        if r.tool == tool_name and r.ok:
            try:
                doc = load_output(paths, r.output_id)
            except FileNotFoundError:
                continue
            if where is None or where(doc):
                return r.output_id, doc["output"]
    return None


def selected(state: RunState) -> Experiment | None:
    return next((e for e in state.experiments if e.selected), None)


def threshold_output(state: RunState, paths: RunPaths) -> tuple[str, dict] | None:
    sel = selected(state)
    if sel is None:
        return None
    return _last_output(state, paths, "threshold_analysis", lambda d: d["output"].get("cv_ref") == sel.ref)


def run_facts(state: RunState, paths: RunPaths) -> list[FactRef]:
    """The numbers (and names) of a run that may be quoted, each pointing into a saved tool output."""
    facts: list[FactRef] = []
    resolver = RefResolver(paths, state)

    def add(label: str, got: tuple[str, dict] | None, path: str, fmt: str | None = None) -> None:
        if got is None:
            return
        f = FactRef(label, got[0], path, fmt, None)
        try:
            value = resolver.value(_ref(f.output_id, path))
            format_with(value, fmt)
        except RefError:
            return
        facts.append(FactRef(label, got[0], path, fmt, value))

    def last(tool_name: str, where=None):
        return _last_output(state, paths, tool_name, where)

    if state.is_clustering:
        rec = last("recommend_k")
        add("verdict", rec, "verdict")
        add("why this number of segments", rec, "reason")
        add("number of segments", rec, "k")
        add("method", rec, "algorithm_name")
        add("silhouette (separation)", rec, "silhouette", "round2")
        add("silhouette of structure-free data", rec, "null_silhouette", "round2")
        add("stability under resampling", rec, "stability", "round2")
        add("best stability found", rec, "best_stability_any", "round2")
        scores = last("choose_k")
        add("rows used", scores, "n_rows")
        prof = last("cluster_profiles") if state.clustering and state.clustering.meaningful else None
        names = {s.cluster: s.name for s in state.segments}
        clusters = prof[1]["clusters"] if prof else []
        # share the room evenly, so that the last segments are never cut off: a share plus pairs per segment
        per_segment = (MAX_FACTS - len(facts)) // max(len(clusters), 1)
        n_features = min(3, max(1, (per_segment - 1) // 2))
        row_counts = per_segment >= 2 + 2 * n_features
        for c in clusters:
            n = c["cluster"]
            label = names.get(n, f"segment {n}")
            base = f"clusters[cluster={n}]"
            add(f"{label}: share of rows", prof, f"{base}.share", "pct")
            if row_counts:
                add(f"{label}: rows", prof, f"{base}.size")
            for i, d in enumerate(c["distinguishing"][:n_features]):
                fmt = "pct" if d["kind"] == "category" else "round2"
                what = f"{d['column']} = {d['value']}" if d["value"] else d["column"]
                add(
                    f"{label}: {d['direction']} {what} (segment)",
                    prof,
                    f"{base}.distinguishing[{i}].cluster_value",
                    fmt,
                )
                add(f"{label}: {what} (all rows)", prof, f"{base}.distinguishing[{i}].overall_value", fmt)
        return facts[:MAX_FACTS]

    fe = last("final_holdout_evaluation")
    add("metric", fe, "metric")
    add("held-out test score", fe, "test_score")
    add("cross-validated score (train)", fe, "cv_mean")
    add("fold standard deviation", fe, "cv_std")
    add("held-out score within cross-validation noise", fe, "within_cv_noise")
    add("training rows", fe, "n_train")
    add("held-out rows", fe, "n_test")
    lb = last("leaderboard")
    add("selected model", lb, "selected_family")
    add("why it was selected", lb, "selection_reason")
    add("do-nothing baseline score (cross-validation)", lb, "dummy_mean")
    if lb:
        for i, row in enumerate(lb[1]["rows"][:5]):
            add(f"cross-validation score of {row['family']}", lb, f"rows[{i}].mean")
    add("overfitting of the selected model", last("overfit_gap"), "severity")
    shap = last("shap_global") or last("permutation_importance")
    if shap:
        for i, f in enumerate(shap[1]["features"][:5]):
            add(f"influence share of {f['feature']}", shap, f"features[{i}].share", "pct")
    th = threshold_output(state, paths)
    add("suggested decision threshold", th, "recommended.threshold", "round2")
    add("recall at that threshold", th, "recommended.recall", "pct")
    add("precision at that threshold", th, "recommended.precision", "pct")
    add("stated target met", th, "target_met")
    add("requested threshold", th, "chosen_point.threshold", "round2")
    add("recall at the requested threshold", th, "chosen_point.recall", "pct")
    add("precision at the requested threshold", th, "chosen_point.precision", "pct")
    return facts[:MAX_FACTS]


def _ref(output_id: str, path: str):
    from dsagent.core.refs import Ref

    return Ref(output_id, path)


def exclusions(state: RunState) -> list[dict[str, str]]:
    """Excluded columns with who excluded them and the recorded reason (placeholders of THIS run
    unresolved)."""
    out = []
    excluded = set(state.excluded_columns())
    for d in state.decisions:
        if d.column in excluded and d.action == "exclude_column" and d.status == "approved":
            if d.column not in {x["column"] for x in out}:
                out.append({"column": d.column, "by": d.agent, "reason": d.rationale})
    return out


# ======================================================================================================
# inspect_dataset
# ======================================================================================================
class ColumnInfo(Row):
    name: str
    type: str
    n_missing: int
    n_unique: int


class InspectDatasetInput(ToolInput):
    pass


class InspectDatasetOutput(ToolOutput):
    filename: str
    n_rows: int
    n_columns: int
    sampled: bool
    columns: list[ColumnInfo]

    def llm_view(self) -> dict[str, Any]:
        return {
            "output_id": self.output_id,
            "summary": self.summary,
            "fields": [
                "n_rows",
                "n_columns",
                "columns[name=<column>].n_missing",
                "columns[name=<column>].n_unique",
            ],
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": [
                f"{c.name} ({c.type}, {c.n_unique} distinct, {c.n_missing} missing)"
                for c in self.columns[:40]
            ],
        }


@tool()
def inspect_dataset(ctx: ToolContext, inp: InspectDatasetInput) -> InspectDatasetOutput:
    """Look at the dataset being discussed: rows, columns, each column's type, missing and distinct counts."""
    meta = env_of(ctx).dataset
    if meta is None:
        raise ValueError("No dataset is attached to this chat. Ask the user to upload a file.")
    return InspectDatasetOutput(
        summary=f"{meta.filename}: {meta.n_rows_used} rows and {meta.n_cols} columns.",
        filename=meta.filename,
        n_rows=meta.n_rows_used,
        n_columns=meta.n_cols,
        sampled=meta.sampled,
        columns=[
            ColumnInfo(name=c.name, type=c.semantic_type, n_missing=c.n_missing, n_unique=c.n_unique)
            for c in meta.columns
        ],
    )


# ======================================================================================================
# start_run
# ======================================================================================================
_AFFIRM = re.compile(
    r"^\W*(?:yes|y|yeah|yep|yup|correct|right|sure|ok|okay|exactly|confirmed?|please do|go(?: ahead)?|do it|"
    r"that(?:'s| is)? (?:right|it|the one))\b",
    re.IGNORECASE,
)
_NO_TARGET = re.compile(r"\bno target\b|\bnothing to predict\b|\bunsupervised\b", re.IGNORECASE)


def mentions(text: str, name: str) -> bool:
    flexible = re.escape(name).replace("_", r"[\s_-]?")
    return bool(re.search(rf"(?<![A-Za-z0-9_]){flexible}(?![A-Za-z0-9_])", text, re.IGNORECASE))


def target_confirmed(env: ChatEnv, target: str) -> bool:
    """The user's own words name the column, or they said yes to a question that named it."""
    if any(mentions(m, target) for m in env.user_messages):
        return True
    return bool(
        env.user_messages
        and _AFFIRM.search(env.user_messages[-1])
        and "?" in env.last_assistant
        and mentions(env.last_assistant, target)
    )


def clustering_confirmed(env: ChatEnv) -> bool:
    if any(wants_clustering(m) or _NO_TARGET.search(m) for m in env.user_messages):
        return True
    return bool(
        env.user_messages
        and _AFFIRM.search(env.user_messages[-1])
        and "?" in env.last_assistant
        and re.search(r"segment|group|cluster", env.last_assistant, re.IGNORECASE)
    )


def user_goal(env: ChatEnv, target: str | None) -> str:
    """The run's goal, in the user's OWN words only: the language model cannot add instructions (such as
    columns to leave out) to what the pipeline agents read."""
    said = [m.strip() for m in env.user_messages if m.strip() and not (_AFFIRM.search(m) and len(m) < 40)]
    text = " ".join(said)[-400:].strip()
    if target is None:
        return text or "group the rows into segments"
    if not text:
        return f"predict {target}"
    return text if mentions(text, target) else f"{text} (predict {target})"


class StartRunInput(ToolInput):
    task: Literal["prediction", "clustering"]
    target: str | None = Field(None, description="The column to predict (prediction only).")
    metric: str | None = None


class StartRunOutput(ToolOutput):
    run_id: str
    task: str
    target: str | None


@tool()
def start_run(ctx: ToolContext, inp: StartRunInput) -> StartRunOutput:
    """Start an analysis run on the attached dataset. Only after the user named the target column, said yes to
    your question about it, or asked for segments / groups (clustering)."""
    env = env_of(ctx)
    if env.backend is None or env.dataset is None:
        raise ValueError("No dataset is attached to this chat, so no run can be started.")
    if env.actions:
        raise ValueError("A run was already started in this reply.")
    names = [c.name for c in env.dataset.columns]
    if inp.task == "clustering":
        if inp.target:
            raise ValueError("Clustering has no target column.")
        if not clustering_confirmed(env):
            raise ValueError(
                "The user has not asked for segments. Ask: 'Should I group the rows into segments instead of "
                "predicting a column?'"
            )
    else:
        if inp.target is None or inp.target not in names:
            raise ValueError(f"target must be one of the columns: {', '.join(names[:30])}")
        if not target_confirmed(env, inp.target):
            raise ValueError(
                f"The user has not confirmed the target. Ask: \"Is '{inp.target}' the column you "
                f'want to predict?"'
            )
    metric = inp.metric if inp.task == "prediction" else None
    run_id = env.backend.start_run(
        goal=user_goal(env, inp.target), target=inp.target, task=inp.task, metric=metric
    )
    env.actions.append({"type": "run_started", "run_id": run_id, "task": inp.task, "target": inp.target})
    what = "grouping the rows into segments" if inp.task == "clustering" else f"predicting {inp.target}"
    return StartRunOutput(
        summary=f"Started run {run_id}: {what}.", run_id=run_id, task=inp.task, target=inp.target
    )


# ======================================================================================================
# get_run_status
# ======================================================================================================
class Fact(Row):
    label: str
    value: float | int | str | bool | None
    ref: str  # the placeholder to copy into a reply


class RunStatusInput(ToolInput):
    run_id: str | None = Field(None, description="Default: the run being discussed.")


class RunStatusOutput(ToolOutput):
    run_id: str
    condition: str
    task: str | None
    target: str | None
    steps: list[str]
    stop_reason: str | None
    excluded: list[str]
    segments: list[str]
    facts: list[Fact]

    def llm_view(self) -> dict[str, Any]:
        return {
            "output_id": self.output_id,
            "summary": self.summary,
            "condition": self.condition,
            "steps": self.steps,
            "stop_reason": self.stop_reason,
            "excluded": self.excluded,
            "segments": self.segments,
            "facts": [f"{f.label}: {f.ref}  (now {f.value})"[:400] for f in self.facts],
        }


@tool()
def get_run_status(ctx: ToolContext, inp: RunStatusInput) -> RunStatusOutput:
    """Where a run stands, and the results that may be quoted, each with the placeholder to copy."""
    env = env_of(ctx)
    state, paths = read_run(env, inp.run_id)
    condition = run_condition(state, paths)
    facts = []
    for i, f in enumerate(run_facts(state, paths)):
        if state.run_id == env.run_id:
            placeholder = f.ref
        else:  # another run's output ids would clash with this run's: quote this tool's own copy
            placeholder = (
                "{{ref:" + f"{ctx.current_output_id}.facts[{i}].value" + (f"|{f.fmt}" if f.fmt else "") + "}}"
            )
        facts.append(Fact(label=f.label, value=f.value, ref=placeholder))
    steps = [f"{s.kind.value}: {s.status}" for s in state.plan.steps] if state.plan else []
    return RunStatusOutput(
        summary=f"Run {state.run_id} is {condition}.",
        run_id=state.run_id,
        condition=condition,
        task=state.dataset.task_type,
        target=state.dataset.target,
        steps=steps,
        stop_reason=state.stop_reason,
        excluded=state.excluded_columns(),
        segments=[s.name for s in state.segments],
        facts=facts,
    )


# ======================================================================================================
# explain_finding
# ======================================================================================================
class ExplainFindingInput(ToolInput):
    finding_id: str = Field(description="A finding id such as F3.")


class EvidenceValue(Row):
    ref: str
    tool: str
    value: str


class ExplainFindingOutput(ToolOutput):
    finding_id: str
    severity: str
    category: str
    by: str
    title: str
    detail: str  # with this run's placeholders: copy them as they are
    columns: list[str]
    evidence: list[EvidenceValue]

    def llm_view(self) -> dict[str, Any]:
        return self.model_dump(exclude={"evidence"}) | {
            "evidence": [f"{e.ref} = {e.value} ({e.tool})"[:300] for e in self.evidence]
        }


@tool()
def explain_finding(ctx: ToolContext, inp: ExplainFindingInput) -> ExplainFindingOutput:
    """One finding of the run being discussed: what it says and the values behind it."""
    env = env_of(ctx)
    state, paths = read_run(env, None)
    f = next((x for x in state.findings if x.id == inp.finding_id), None)
    if f is None:
        raise ValueError(
            f"No finding {inp.finding_id!r}. Known: {', '.join(x.id for x in state.findings) or 'none'}"
        )
    resolver = RefResolver(paths, state)
    tools = {r.output_id: r.tool for r in state.tool_calls}
    evidence = []
    for e in f.evidence:
        try:
            value = resolver.value(e, scalar=False)
        except RefError:
            continue
        text = (
            json.dumps(value, ensure_ascii=False, default=str)
            if isinstance(value, (dict, list))
            else str(value)
        )
        evidence.append(
            EvidenceValue(
                ref="{{ref:" + f"{e.output_id}.{e.field}" + "}}",
                tool=tools.get(e.output_id, ""),
                value=text[:240],
            )
        )
    return ExplainFindingOutput(
        summary=f"Finding {f.id} ({f.severity}) from {f.agent}.",
        finding_id=f.id,
        severity=f.severity,
        category=f.category,
        by=f.agent,
        title=f.title,
        detail=f.detail,
        columns=f.columns,
        evidence=evidence,
    )


# ======================================================================================================
# compare_runs
# ======================================================================================================
class CompareRunsInput(ToolInput):
    run_a: str | None = Field(None, description="The base run. Default: the parent of run_b, else this run.")
    run_b: str | None = Field(None, description="The other run. Default: the latest what-if of this run.")


class CompareRunsOutput(ToolOutput):
    run_a: str
    run_b: str
    change: str | None
    task: str
    metric: str | None = None
    higher_is_better: bool | None = None
    a_model: str | None = None
    b_model: str | None = None
    a_score: float | None = None  # cross-validation, training data
    b_same_model_score: float | None = None  # the base run's model refit under the change
    same_model_difference: float | None = None  # b minus a
    difference_standard_error: float | None = None
    b_best_score: float | None = None
    new_metric: str | None = None  # set when the change is another metric
    a_new_metric_score: float | None = None
    b_new_metric_score: float | None = None
    verdict: str | None = None
    a_threshold: float | None = None
    a_recall: float | None = None
    a_precision: float | None = None
    b_threshold: float | None = None
    b_recall: float | None = None
    b_precision: float | None = None
    a_segments: int | None = None
    b_segments: int | None = None
    a_silhouette: float | None = None
    b_silhouette: float | None = None
    a_stability: float | None = None
    b_stability: float | None = None
    agreement_ari: float | None = None  # clustering: same rows grouped alike? (1 = identical)

    def llm_view(self) -> dict[str, Any]:
        d = {k: v for k, v in self.model_dump().items() if v is not None}
        d["note"] = "cite as {{ref:<output_id>.<field>}}; shares / recall / precision with |pct"
        return d


def latest_child(env: ChatEnv, run_id: str) -> str | None:
    found = []
    for d in Path(env.runs_root).iterdir():
        f = d / "state.json"
        if d.is_dir() and not d.name.startswith("_") and f.exists():
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if doc.get("parent_run_id") == run_id:
                found.append((doc.get("created_at", ""), d.name))
    return max(found)[1] if found else None


def _fold_scores(paths: RunPaths, e: Experiment) -> list[float]:
    ref = e.ref or e.output_id
    oid, _, part = ref.partition(":")
    try:
        out = load_output(paths, oid)["output"]
    except FileNotFoundError:
        return []
    out = out.get(part, out) if part else out
    return [v for v in out.get("fold_scores", []) if v is not None]


def _same_model(state: RunState, base: Experiment) -> Experiment | None:
    return next(
        (e for e in state.experiments if e.model_family == base.model_family and e.params == base.params),
        None,
    )


@tool()
def compare_runs(ctx: ToolContext, inp: CompareRunsInput) -> CompareRunsOutput:
    """Compare two finished runs (usually a run and its what-if child) on cross-validation scores from the
    training data. The held-out test split is not involved."""
    env = env_of(ctx)
    b_id = inp.run_b
    if b_id is None:
        if env.run_id is None:
            raise ValueError("There is no run to compare.")
        current, _ = read_run(env, None)
        b_id = latest_child(env, env.run_id) or (env.run_id if current.parent_run_id else None)
        if b_id is None:
            raise ValueError("This run has no what-if run yet: use what_if first.")
    b, bp = read_run(env, b_id)
    a, ap = read_run(env, inp.run_a or b.parent_run_id or env.run_id)
    if a.run_id == b.run_id:
        raise ValueError("Give two different runs.")
    if run_condition(b, bp) == "running":
        raise ValueError(f"Run {b.run_id} is still running; try again when it has finished.")
    common = dict(run_a=a.run_id, run_b=b.run_id, change=b.whatif, task=a.dataset.task_type or "unknown")
    if a.dataset.sha256 != b.dataset.sha256:
        raise ValueError("The two runs used different data files; their scores are not comparable.")
    if a.is_clustering or b.is_clustering:
        return _compare_clusterings(a, ap, b, bp, common)
    sa, sb = selected(a), selected(b)
    if sa is None or sb is None:
        raise ValueError("Both runs need a selected model.")
    metric = sa.cv.get("metric")
    higher = bool(sa.cv.get("higher_is_better", True))
    out: dict[str, Any] = dict(
        metric=metric, higher_is_better=higher, a_model=sa.model_family, b_model=sb.model_family,
        a_score=sa.metrics.get(metric), b_best_score=sb.metrics.get(metric),
    )  # fmt: skip
    other = sb.cv.get("metric")
    if other != metric:
        out |= {
            "new_metric": other,
            "a_new_metric_score": sa.metrics.get(other),
            "b_new_metric_score": sb.metrics.get(other),
        }
    same = _same_model(b, sa)
    verdict = "not directly comparable"
    if same is not None and same.metrics.get(metric) is not None:
        out["b_same_model_score"] = same.metrics[metric]
        diff = same.metrics[metric] - sa.metrics[metric]
        out["same_model_difference"] = diff
        if same.cv.get("metric") == metric:
            x, y = _fold_scores(ap, sa), _fold_scores(bp, same)
        else:
            x, y = [], []
        if len(x) == len(y) >= 2 and same.cv.get("fingerprint") == sa.cv.get("fingerprint"):
            d = np.asarray(y) - np.asarray(x)
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            out["difference_standard_error"] = se
            if abs(diff) <= max(se, 1e-12):
                verdict = "no clear difference (within one standard error)"
            else:
                verdict = "better with the change" if (diff > 0) == higher else "worse with the change"
        else:
            verdict = "difference shown without a fold-by-fold check (another metric or folds)"
    out["verdict"] = verdict
    ta, tb = threshold_output(a, ap), threshold_output(b, bp)
    if ta:
        r = ta[1]["recommended"]
        out |= {"a_threshold": r["threshold"], "a_recall": r["recall"], "a_precision": r["precision"]}
    if tb:
        r = tb[1].get("chosen_point") or tb[1]["recommended"]
        out |= {"b_threshold": r["threshold"], "b_recall": r["recall"], "b_precision": r["precision"]}
    return CompareRunsOutput(
        summary=f"Compared {a.run_id} with {b.run_id} ({b.whatif or 'another run'}): {verdict}.",
        **common,
        **out,
    )


def _compare_clusterings(
    a: RunState, ap: RunPaths, b: RunState, bp: RunPaths, common: dict
) -> CompareRunsOutput:
    from sklearn.metrics import adjusted_rand_score

    from dsagent.tools.features import to_model_frame
    from dsagent.tools.scoring import MODEL_DIR, ScoringError, load_card, load_pipeline

    out: dict[str, Any] = {}
    labels = []
    frame = load_train(a, ap.root)  # a clustering run's saved frame: every row (there is no test split)
    for prefix, state, paths in (("a", a, ap), ("b", b, bp)):
        rec = _last_output(state, paths, "recommend_k")
        if rec is None:
            raise ValueError("Both runs need a finished clustering step.")
        o = rec[1]
        out |= {
            f"{prefix}_segments": o["k"] or 0,
            f"{prefix}_silhouette": o["silhouette"],
            f"{prefix}_stability": o["stability"],
        }
        try:
            card = load_card(paths.dir / MODEL_DIR)
            names = [f.name for f in card.features]
            X = to_model_frame(frame, names, {f.name: f.semantic_type for f in card.features})
            labels.append(load_pipeline(paths.dir / MODEL_DIR).predict(X))
        except ScoringError:
            pass
    ari = finite(adjusted_rand_score(labels[0], labels[1])) if len(labels) == 2 else None
    verdict = f"{out['a_segments']} segments before, {out['b_segments']} after the change"
    return CompareRunsOutput(
        summary=f"Compared {a.run_id} with {b.run_id}: {verdict}.",
        verdict=verdict,
        agreement_ari=ari,
        **common,
        **out,
    )


# ======================================================================================================
# what_if
# ======================================================================================================
def what_if_problems(state: RunState, change: WhatIfChange) -> list[str]:
    """Why a requested change is not allowed (empty = fine). Also applied by the code that executes it."""
    problems: list[str] = []
    names = [c.name for c in state.dataset.columns]
    excluded = set(state.excluded_columns())
    policy = set(state.policy_excluded_columns())
    if change.empty:
        problems.append("say what to change: columns to drop or add, a metric, or a threshold / target")
    for c in [*change.drop_columns, *change.add_columns]:
        if c not in names:
            problems.append(f"'{c}' is not a column of this dataset")
        elif c == state.dataset.target:
            problems.append(f"'{c}' is the target; it can neither be dropped nor used as a feature")
    for c in change.drop_columns:
        if c in excluded:
            problems.append(f"'{c}' is already excluded")
    for c in change.add_columns:
        if c in policy and c in excluded:
            problems.append(POLICY_MESSAGE.format(column=c))
        elif (
            c in names and c != state.dataset.target and c not in excluded and not _dropped_by_spec(state, c)
        ):
            problems.append(f"'{c}' is already used")
    task = state.dataset.task_type
    if task == "clustering":
        if change.metric or change.threshold is not None or change.target_recall or change.target_precision:
            problems.append("a clustering run has no metric or threshold; only columns can be changed")
    else:
        if change.metric and task:
            try:
                get_metric(change.metric, task)
            except KeyError as exc:
                problems.append(str(exc.args[0]))
        wants_threshold = (
            change.threshold is not None
            or change.target_recall is not None
            or change.target_precision is not None
        )
        if wants_threshold and task != "binary":
            problems.append("thresholds and recall / precision targets exist only for yes/no targets")
    return problems


def _dropped_by_spec(state: RunState, column: str) -> bool:
    return any(
        s.get("op") == "drop" and column in s.get("columns", [])
        for s in (state.feature_spec or {}).get("steps", [])
    )


class WhatIfInput(WhatIfChange):
    run_id: str | None = Field(None, description="The run to start from. Default: the run being discussed.")


class WhatIfOutput(ToolOutput):
    parent_run_id: str
    child_run_id: str
    change: str


@tool()
def what_if(ctx: ToolContext, inp: WhatIfInput) -> WhatIfOutput:
    """Re-run the modeling (or clustering) steps with a change, as a NEW child run; the original is untouched.
    The child is judged by cross-validation on training data only. Columns excluded by policy
    cannot be added."""
    env = env_of(ctx)
    if env.backend is None:
        raise ValueError("Runs cannot be started from here.")
    if env.actions:
        raise ValueError("A run was already started in this reply.")
    state, paths = read_run(env, inp.run_id)
    if run_condition(state, paths) != "finished":
        raise ValueError("What-if needs a finished run.")
    change = WhatIfChange(**inp.model_dump(exclude={"run_id"}))
    problems = what_if_problems(state, change)
    if problems:
        raise ValueError("; ".join(problems))
    child = env.backend.start_what_if(state.run_id, change)
    env.actions.append({"type": "what_if_started", "run_id": child, "parent_run_id": state.run_id})
    return WhatIfOutput(
        summary=f"Started what-if run {child}: {change.describe()}. It takes a minute or two.",
        parent_run_id=state.run_id,
        child_run_id=child,
        change=change.describe(),
    )
