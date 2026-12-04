"""Pieces shared by the specialist agents: the finding draft, number/evidence validation, direct tool calls.

Findings follow one contract everywhere (see the prompts' ``NUMBER_RULES``):

- numbers appear in titles and details ONLY as ``{{ref:<output_id>.<path>}}`` placeholders, resolved from saved
  tool outputs; a bare number is rejected and sent back to the agent;
- column and feature names may appear as plain text (even when they contain digits);
- every finding cites at least one (output_id, field) evidence reference that exists.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.auditor import evidence_problems, prose_problems
from dsagent.agents.runtime import call_tool  # noqa: F401  (re-exported)
from dsagent.core.context import ToolContext
from dsagent.core.outputs import load_output
from dsagent.core.refs import RefResolver
from dsagent.core.state import EvidenceRef, Finding, RunState, Severity
from dsagent.tools.critique import names_for_run

logger = logging.getLogger("dsagent.agents.common")

NUMBER_RULES = """Writing rules (checked by code, a violation is sent back to you):
- Numbers (scores, counts, shares, sizes, thresholds) may appear ONLY as placeholders \
{{ref:<output_id>.<path>}} that code fills in from tool outputs, e.g. {{ref:leaderboard-012.rows[0].mean}}. \
Never type a digit as a number yourself.
- Shares and proportions are stored as fractions (0.018). To show one as a percentage add |pct to the \
placeholder: {{ref:outliers-014.rows[3].pct_robust_z|pct}} prints 1.8%. Other formats: |int (whole number), \
|round2 (two decimals). Use |pct for every share, rate or fraction (fields named share, pct_*, *_share).
- Column and feature names are not numbers: write them as plain text, even if they contain digits.
- The user's own target (e.g. a recall of so many percent) is a number too: write "the recall target", or cite \
threshold_analysis target_value|pct once that output exists. Row numbers are numbers: say "one customer".
- Path syntax: a.b, list[0].x, list[key=value].x (pick a list element by a field). A path must end on a single \
value. Text values (a model family, a verdict) can be cited too.
- Older tool results in this conversation are shrunk to their output_id, summary and field names. Cite what \
you need from them with those field names, or from `summary`.
- Cite evidence as (output_id, field) pairs; every finding needs at least one.
- Be concise: at most three or four findings, one or two short sentences each.
- Never write that a check is missing, unverified or not covered when a tool covers it. A recall / precision / \
F1 target in the goal is checked by code with threshold_analysis (and probabilities with calibration_check) on \
the selected model during the modeling step; cite those outputs, or leave the target to the Model Builder."""

# "a check is missing" claims about things the system always computes (see ``missing_check_problems``)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_TARGET_TOPIC = re.compile(
    r"\b(recall|precision|f1|sensitivity|threshold|(?:goal|user|stated|business)[\s-]+(?:target|requirement)|"
    r"(?:recall|precision)[\s-]+(?:target|floor|requirement))\b",
    re.IGNORECASE,
)
_CALIBRATION_TOPIC = re.compile(r"\b(calibrat\w*|brier|reliability)\b", re.IGNORECASE)
_MISSING_CLAIM = re.compile(
    r"\b(?:not|never|nor|no\s+one)\s+(?:yet\s+|been\s+|explicitly\s+|directly\s+|formally\s+)*"
    r"(?:verified|checked|assessed|evaluated|validated|confirmed|computed|measured|covered|tested|analy[sz]ed|"
    r"examined|reported)\b|\bun(?:verified|checked|tested|assessed|confirmed)\b|"
    r"\bno\s+(?:threshold|calibration|recall|precision)[\s-]*(?:analysis|check|figure|result|is\s+reported)\b|"
    r"\b(?:has|have|was|were)\s+not\s+(?:been\s+)?(?:run|called)\b|\b(?:is|are|remains?)\s+missing\b|"
    r"\bcannot\s+(?:yet\s+)?(?:be\s+)?(?:verif|confirm)",
    re.IGNORECASE,
)


def missing_check_problems(text: str, where: str, state: RunState) -> list[str]:
    """Reject prose that calls a goal-target or calibration check missing / unverified when the system computes
    it: ``threshold_analysis`` (binary targets) and ``calibration_check`` (classification) run in code on the
    selected model in the modeling step. Purely textual + ``state.tool_calls``; no LLM."""
    task = state.dataset.task_type
    have = {r.tool: r.output_id for r in state.tool_calls if r.ok and r.tool in ("threshold_analysis", "calibration_check")}
    problems: list[str] = []
    for sentence in _SENTENCE.split(text or ""):
        if not _MISSING_CLAIM.search(sentence):
            continue
        for tool, topic, applies in (
            ("threshold_analysis", _TARGET_TOPIC, task == "binary"),
            ("calibration_check", _CALIBRATION_TOPIC, task in ("binary", "multiclass")),
        ):
            if not (topic.search(sentence) and (applies or tool in have)):
                continue
            how = (
                f"{tool} already ran ({have[tool]}); cite it instead"
                if tool in have
                else f"{tool} runs automatically on the selected model in the modeling step, so it is not "
                "missing; leave it to the Model Builder"
            )
            problems.append(f'{where} says a check is missing or unverified ("{sentence.strip()[:90]}"), but {how}')
            break
    return problems

# where a decision threshold comes from: threshold_analysis uses OUT-OF-FOLD predictions on the train split
THRESHOLD_SOURCE = (
    "The decision threshold was chosen on cross-validation (out-of-fold) predictions from the training data, "
    "not on the held-out test split."
)
THRESHOLD_RULE = (
    "A decision threshold (threshold_analysis) is chosen on cross-validation predictions from the TRAINING data. "
    "If you mention where it was chosen, say exactly that; never say it was chosen on the evaluation, test or "
    "held-out data."
)
_WRONG_SOURCE = re.compile(
    r"\b(?:chosen|selected|picked|tuned|set|optimi[sz]ed|determined|derived|fitted|calibrated)\b"
    r"(?:\s+(?!not\b|never\b)[\w-]+){0,2}?\s+(?:on|from|using|against)\s+(?:the\s+)?(?:very\s+)?(?:same\s+)?"
    r"(?:final\s+)?(?:evaluation|eval|test(?:ing)?|held[\s-]?out|hold[\s-]?out)\b",
    re.IGNORECASE,
)


def threshold_source_problems(text: str, where: str) -> list[str]:
    """Reject prose saying the decision threshold was chosen on the evaluation / test / held-out data. It was
    not: ``threshold_analysis`` only ever sees out-of-fold predictions on the train split. Purely textual."""
    problems: list[str] = []
    for sentence in _SENTENCE.split(text or ""):
        if not re.search(r"threshold|cut[\s-]?off", sentence, re.IGNORECASE):
            continue
        m = _WRONG_SOURCE.search(sentence)
        if m is None or re.search(r"\b(?:not|never)\s+$", sentence[: m.start()], re.IGNORECASE):
            continue
        problems.append(
            f'{where} says the threshold was "{m.group(0)}", which is wrong: it was chosen on cross-validation '
            "(out-of-fold) predictions from the training data; rewrite that sentence"
        )
    return problems


FindingCategory = Literal[
    "profile", "quality", "leakage", "feature", "model", "tuning", "explain", "critique"
]


class FindingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: FindingCategory | None = Field(None, description="Optional: the system assigns it.")
    severity: Severity
    title: str = Field(
        max_length=140, description="Short headline. Numbers only as {{ref:...}} placeholders."
    )
    detail: str = Field(
        max_length=700, description="1-3 sentences. Numbers only as {{ref:<output_id>.<path>}} placeholders."
    )
    columns: list[str] = Field(default_factory=list, description="Dataset columns this finding is about.")
    evidence: list[EvidenceRef] = Field(min_length=1, description="(output_id, field) pairs it relies on.")


def finding_problems(
    drafts: list[FindingDraft],
    state: RunState,
    resolver: RefResolver,
    names: list[str],
    allowed_categories: tuple[str, ...],
) -> list[str]:
    """Deterministic checks for a batch of findings (placeholders resolve, no bare numbers, evidence exists,
    columns exist, category belongs to this agent)."""
    columns = [c.name for c in state.dataset.columns]
    problems: list[str] = []
    for i, f in enumerate(drafts):
        tag = f"finding {i + 1}"
        problems += prose_problems(f.title, f"{tag} title", resolver, names)
        problems += prose_problems(f.detail, f"{tag} detail", resolver, names)
        problems += missing_check_problems(f"{f.title}. {f.detail}", tag, state)
        problems += threshold_source_problems(f"{f.title}. {f.detail}", tag)
        problems += evidence_problems(f.evidence, resolver, tag)
        unknown = [c for c in f.columns if c not in columns]
        if unknown:
            problems.append(f"{tag}: unknown column(s) {unknown}")
    return problems


def add_findings(state: RunState, agent: str, drafts: list[FindingDraft], category: str) -> list[Finding]:
    """Record findings under ``category`` (assigned by code: the agent's own, whatever the LLM wrote)."""
    out = []
    for f in drafts:
        fin = Finding(
            id=f"F{next_finding_number(state)}",
            agent=agent,
            category=category,  # type: ignore[arg-type]
            severity=f.severity,
            title=f.title,
            detail=f.detail,
            columns=f.columns,
            evidence=f.evidence,
        )
        state.findings.append(fin)
        out.append(fin)
    return out


def drop_findings_by(state: RunState, agents: set[str]) -> None:
    """Forget findings written by ``agents`` (a reopened step rewrites them). Ids stay unique because new ids
    continue from the highest remaining one."""
    state.findings = [f for f in state.findings if f.agent not in agents]


def next_finding_number(state: RunState) -> int:
    nums = [int(f.id[1:]) for f in state.findings if f.id[1:].isdigit()]
    return max(nums, default=0) + 1


def run_names(state: RunState, ctx: ToolContext) -> list[str]:
    assert ctx.paths is not None
    return names_for_run(state, ctx.paths)


def load_tool_output(ctx: ToolContext, output_id: str) -> dict[str, Any]:
    assert ctx.paths is not None
    return load_output(ctx.paths, output_id).get("output") or {}


def turn_outputs(
    ctx: ToolContext, state: RunState, tool: str, since: int
) -> list[tuple[str, dict[str, Any]]]:
    """(output_id, output) of the successful ``tool`` calls recorded after index ``since`` in tool_calls."""
    out = []
    for r in state.tool_calls[since:]:
        if r.tool == tool and r.ok:
            out.append((r.output_id, load_tool_output(ctx, r.output_id)))
    return out
