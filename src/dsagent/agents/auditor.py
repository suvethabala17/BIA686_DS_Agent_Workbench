"""Data Auditor agent: profiling + data-quality + leakage review (ARCHITECTURE.md section 3).

The agent decides WHICH tools to run and in what order; the tools do every calculation. It ends each turn by
submitting findings. A deterministic validator checks the submission before it is accepted:

- every evidence reference and every ``{{ref:<output_id>.<field>}}`` placeholder must point at a real,
  successful
  tool output of this run (``resolve_refs`` semantics), and
- numbers may appear in prose ONLY as placeholders (a bare digit is rejected and the LLM must fix it),
- named columns must exist in the dataset.

Rejections are sent back to the LLM as tool errors, so the agent can correct itself within its attempt budget.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult, call_tool, compact_result
from dsagent.core.context import ToolContext
from dsagent.core.plan import DATA_AUDITOR
from dsagent.core.refs import RefError, RefResolver, find_bare_numbers
from dsagent.core.state import EvidenceRef, Finding, PlanStep, RunState, Severity, StepKind
from dsagent.tools.clustering import PREPROCESSING_TEXT

logger = logging.getLogger("dsagent.agents.auditor")

PROFILE_TOOLS: tuple[str, ...] = (
    "profile_dataset",
    "target_distribution",
    "association_with_target",
    "histogram",
    "bar_top_k",
    "missingness_matrix",
    "correlation_heatmap",
    "target_distribution_chart",
)
QUALITY_TOOLS: tuple[str, ...] = (
    "duplicates",
    "constant_and_near_constant",
    "id_like_columns",
    "high_cardinality",
    "outliers",
    "type_inconsistencies",
    "single_feature_leakage_screen",
    "temporal_leakage_check",
    "target_proxy_names",
)
AUDITOR_TOOLS: tuple[str, ...] = PROFILE_TOOLS + QUALITY_TOOLS  # the allowlist enforced by the runtime
STEP_TOOLS: dict[StepKind, tuple[str, ...]] = {
    StepKind.profile: PROFILE_TOOLS,
    StepKind.quality: QUALITY_TOOLS,
}

SYSTEM_PROMPT = """You are the Data Auditor of a data-science workbench. You inspect a dataset ONLY through \
tools. \
You never calculate or recall numbers yourself.

How to work:
- Choose which tools to run and in what order. Call one tool at a time. Do not repeat a call with the same
  arguments.
- Each tool result has an output_id and fields. Cite evidence as (output_id, field path). Path syntax: a.b, \
list[0].x, list[column=name].x (match a list element by a key).
- NEVER type a digit in a finding title or detail. Wherever a number belongs, write a placeholder \
{{ref:<output_id>.<path>}}, e.g. {{ref:duplicates-003.pct_duplicate}} or \
{{ref:single_feature_leakage_screen-007.issues[0].metrics.cv_score}}. Shares and proportions are stored as \
fractions: add |pct to show a percentage, e.g. {{ref:duplicates-003.pct_duplicate|pct}} prints 1.8%. Always \
use |pct for fields named share, pct_* or *_share. Placeholders are filled in by code.
- When finished, call submit_audit exactly once. One finding per distinct problem (a leaked column is its \
  own \
finding with category "leakage", and it MUST list the leaking column names in `columns`). Use the tool's own severity for issues it flagged. Report only what tools \
showed. \
Each finding needs at least one evidence reference; for "nothing wrong" use the tool's "summary" field."""

STEP_TASKS: dict[StepKind, str] = {
    StepKind.profile: (
        "STEP profile: understand the data. Run profile_dataset and target_distribution first. "
        "Optionally run "
        "association_with_target and at most two charts. Then submit findings about missing data, target "
        "balance/skew, column types and anything else notable (severity info or low unless it is serious)."
    ),
    StepKind.quality: (
        "STEP quality: find data problems and leakage before any modeling. Always run "
        "single_feature_leakage_screen and target_proxy_names. Run temporal_leakage_check if there are "
        "datetime "
        "columns. Run duplicates, id_like_columns, constant_and_near_constant, high_cardinality, "
        "outliers and "
        "type_inconsistencies as far as they matter. Then submit one finding per distinct problem."
    ),
}


class FindingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["profile", "quality", "leakage"]
    severity: Severity
    title: str = Field(max_length=140, description="Short headline. No digits: use {{ref:...}} placeholders.")
    detail: str = Field(
        max_length=700, description="1-3 sentences. Numbers only as {{ref:<output_id>.<path>}} placeholders."
    )
    columns: list[str] = Field(default_factory=list, description="Dataset columns this finding is about.")
    evidence: list[EvidenceRef] = Field(min_length=1, description="(output_id, field) pairs it relies on.")


class AuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[FindingDraft] = Field(min_length=1, max_length=12)


AUDITOR_SPEC = AgentSpec(name=DATA_AUDITOR, allowed_tools=AUDITOR_TOOLS, system_prompt=SYSTEM_PROMPT)


def prose_problems(text: str, label: str, resolver: RefResolver, known_columns: list[str]) -> list[str]:
    """Deterministic checks for agent prose: placeholders must resolve, and no bare numbers."""
    problems = [f"{label}: {p}" for p in resolver.check(text)]
    bare = find_bare_numbers(text, known_columns)
    if bare:
        problems.append(
            f"{label} contains bare number(s) {bare[:4]}; write every number as a "
            "{{ref:<output_id>.<path>}} "
            "placeholder (rephrase to avoid numbers you cannot cite)"
        )
    return problems


def evidence_problems(evidence: list[EvidenceRef], resolver: RefResolver, label: str) -> list[str]:
    out = []
    for ev in evidence:
        try:
            resolver.value(ev, scalar=False)
        except RefError as exc:
            out.append(f"{label} evidence: {exc}")
    return out


def make_validator(state: RunState, resolver: RefResolver):
    columns = [c.name for c in state.dataset.columns]

    def validate(report: AuditReport) -> list[str]:
        problems: list[str] = []
        for i, f in enumerate(report.findings):
            tag = f"finding {i + 1}"
            problems += prose_problems(f.title, f"{tag} title", resolver, columns)
            problems += prose_problems(f.detail, f"{tag} detail", resolver, columns)
            problems += evidence_problems(f.evidence, resolver, tag)
            unknown = [c for c in f.columns if c not in columns]
            if unknown:
                problems.append(f"{tag}: unknown column(s) {unknown}")
            if f.category == "leakage" and not f.columns:
                # An empty list would let the Principal's "every critical finding needs a decision for its
                # columns" rule and the Critic's leakage check pass vacuously (seen in the Phase 4 evals).
                problems.append(f"{tag}: a leakage finding must list the leaking column(s) in `columns`")
        return problems

    return validate


def audit_task(state: RunState, step: PlanStep, dataset_summary: str) -> str:
    view = state.view_for(DATA_AUDITOR)
    return (
        f"{STEP_TASKS[step.kind]}\n\nDataset summary: {dataset_summary}\n"
        f"Run state: {json.dumps(view, separators=(',', ':'), default=str)}"
    )


BATTERY: dict[StepKind, tuple[str, ...]] = {
    StepKind.profile: ("profile_dataset", "target_distribution", "association_with_target"),
    StepKind.quality: (
        "single_feature_leakage_screen",
        "target_proxy_names",
        "temporal_leakage_check",  # only when there are datetime columns
        "duplicates",
        "id_like_columns",
        "constant_and_near_constant",
        "high_cardinality",
        "outliers",
        "type_inconsistencies",
    ),
}
# clustering runs have no target: nothing that looks at one can run
TARGET_TOOLS: frozenset[str] = frozenset(
    {"target_distribution", "association_with_target", "single_feature_leakage_screen", "target_proxy_names",
     "temporal_leakage_check"}
)  # fmt: skip
CLUSTERING_NOTE = (
    "This is a CLUSTERING run: there is no target, so there is no leakage to look for. Report what would distort "
    "the grouping: identifiers, constants, duplicates, heavy outliers, mixed types, columns mostly missing.\n"
    f"{PREPROCESSING_TEXT}\n"
)
BATTERY_TASK = (
    "The system has already run the standard {kind} tools (results below, with their output ids). You need no "
    "tool calls: call submit_audit with at most four findings (one per distinct problem, each 1-2 short "
    "sentences; a leaked column is its own finding with category leakage). Use the tools' own severities. "
    "Findings are about what the tools showed; for 'nothing wrong' cite the tool's summary field. A list item "
    "can be cited as issues[0].metrics.x (position) or issues[columns=name].x."
)


def run_battery(ctx: ToolContext, state: RunState, step: PlanStep) -> list:
    """The standard tool battery for a step, run in code as the Data Auditor. A tool that raises is skipped (its
    failure is recorded in tool_calls like any other)."""
    outs = []
    has_dt = any(c.semantic_type == "datetime" for c in state.dataset.columns)
    for name in BATTERY[step.kind]:
        if state.is_clustering and name in TARGET_TOOLS:
            continue
        if name == "temporal_leakage_check" and not has_dt:
            continue
        try:
            outs.append(call_tool(ctx, AUDITOR_SPEC, name))
        except Exception:  # noqa: BLE001
            logger.exception("auditor battery tool %s failed", name)
    return outs


def run_audit_step(
    runtime: AgentRuntime,
    state: RunState,
    step: PlanStep,
    ctx: ToolContext,
    dataset_summary: str = "",
    battery: bool = False,
) -> TurnResult:
    """One Data Auditor turn for a ``profile`` or ``quality`` step. On success the findings are added to
    ``state.findings`` (ids F1, F2, ...).

    ``battery=True`` (what the graph uses): the standard tools run in code and the agent interprets their
    results in ONE request, which is several times cheaper in tokens than letting the LLM drive them."""
    resolver = RefResolver(ctx.paths, state) if ctx.paths is not None else None
    if resolver is None:
        raise ValueError(
            "The auditor needs a persisted run (ToolContext.from_run) so evidence can be checked."
        )
    submission = Submission(
        name="submit_audit",
        model=AuditReport,
        description="Submit the audit findings for this step. Call once, when you are done.",
        validate=make_validator(state, resolver),
    )
    task = audit_task(state, step, dataset_summary)
    tools = STEP_TOOLS[step.kind]
    if state.is_clustering:
        tools = tuple(t for t in tools if t not in TARGET_TOOLS)
        task = CLUSTERING_NOTE + task
    if battery:
        outs = run_battery(ctx, state, step)
        task = (
            f"STEP {step.kind.value}. Goal: {state.goal.text}. Dataset summary: {dataset_summary}\n"
            + (CLUSTERING_NOTE if state.is_clustering else "")
            + BATTERY_TASK.format(kind=step.kind.value)
            + "\nResults:\n"
            + "\n".join(compact_result(o, max_chars=2400) for o in outs)
        )
        tools = ()
    res = runtime.run_turn(
        AUDITOR_SPEC,
        step=step.id,
        task=task,
        ctx=ctx,
        submission=submission,
        tools=tools,
    )
    if res.ok:
        report: AuditReport = res.submitted
        for f in report.findings:
            state.findings.append(
                Finding(
                    id=f"F{len(state.findings) + 1}",
                    agent=DATA_AUDITOR,
                    category=f.category,
                    severity=f.severity,
                    title=f.title,
                    detail=f.detail,
                    columns=f.columns,
                    evidence=f.evidence,
                )
            )
    return res
