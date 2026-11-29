"""Deterministic exclusion policy: which columns code removes from modeling, decided from TOOL outputs only.

Why this exists: in a Phase 4 eval run the Data Auditor found a post-event column, but the LLM labelled
the finding "high" instead of "critical", the Principal did not exclude it, and the Critic (whose check
read the LLM's severity) signed off a model whose CV score was inflated by the leak. A guarantee must not
depend on what an LLM writes, so the set of columns that MUST NOT be modeled is computed here from the
saved outputs of the quality tools:

* **Mandatory (leakage)**: a column flagged ``critical`` by ``single_feature_leakage_screen`` or
  ``temporal_leakage_check``, or a column ``target_proxy_names`` suspects whose single-feature CV score is at
  least the screen's "high" threshold (near-perfect from one column).
* **Structural**: identifier-like columns (``id_like_columns``) and constant columns
  (``constant_and_near_constant``, kind ``constant``). They carry no honest signal, and excluding them makes
  repeated runs agree.

The graph records each one as a ``Decision`` with ``agent="policy"`` (see ``apply_policy_exclusions``). Only
an explicit ``override_keep`` decision can bring such a column back. The Critic's ``leakage_checklist``
recomputes the mandatory set with the same function, so it never relies on LLM-written severities.

Pure functions of ``RunState`` plus saved outputs: no LLM, no data access.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict

from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.state import Decision, EvidenceRef, RunState

logger = logging.getLogger("dsagent.tools.policy")

PolicyKind = Literal["critical_leakage", "temporal_leakage", "target_proxy_leakage", "id_like", "constant"]
MANDATORY_KINDS: frozenset[str] = frozenset({"critical_leakage", "temporal_leakage", "target_proxy_leakage"})
_PRIORITY = ["critical_leakage", "temporal_leakage", "target_proxy_leakage", "id_like", "constant"]


class PolicyExclusion(BaseModel):
    """One column code excludes, with the tool evidence for it."""

    model_config = ConfigDict(extra="forbid")

    column: str
    kind: PolicyKind
    tool: str
    output_id: str
    evidence_field: str  # path inside the tool output, e.g. ``issues[0].severity``
    rationale: str  # prose with {{ref:...}} placeholders only (no bare numbers; no column name)

    @property
    def mandatory(self) -> bool:
        return self.kind in MANDATORY_KINDS


def _outputs(state: RunState, paths: RunPaths, tool: str) -> list[tuple[str, dict]]:
    out = []
    for rec in state.tool_calls:
        if rec.tool == tool and rec.ok:
            try:
                out.append((rec.output_id, load_output(paths, rec.output_id).get("output") or {}))
            except FileNotFoundError:
                logger.warning("output %s of %s is missing", rec.output_id, tool)
    return out


def _candidates(state: RunState, paths: RunPaths) -> list[PolicyExclusion]:
    found: list[PolicyExclusion] = []

    # 1. a column that alone nearly equals the target (measured by the single-feature screen)
    screens = _outputs(state, paths, "single_feature_leakage_screen")
    for oid, out in screens:
        for i, issue in enumerate(out.get("issues") or []):
            if issue.get("severity") == "critical":
                for col in issue.get("columns") or []:
                    found.append(
                        PolicyExclusion(
                            column=col,
                            kind="critical_leakage",
                            tool="single_feature_leakage_screen",
                            output_id=oid,
                            evidence_field=f"issues[{i}].metrics.cv_score",
                            rationale=(
                                "Policy exclusion: single_feature_leakage_screen found this column alone "
                                f"near-perfect (CV score {{{{ref:{oid}.issues[{i}].metrics.cv_score}}}}), "
                                "the signature of leakage; excluded from modeling before feature "
                                "engineering."
                            ),
                        )
                    )

    # 2. a post-event datetime column
    for oid, out in _outputs(state, paths, "temporal_leakage_check"):
        for i, issue in enumerate(out.get("issues") or []):
            if issue.get("severity") == "critical":
                for col in issue.get("columns") or []:
                    found.append(
                        PolicyExclusion(
                            column=col,
                            kind="temporal_leakage",
                            tool="temporal_leakage_check",
                            output_id=oid,
                            evidence_field=f"issues[{i}].severity",
                            rationale=(
                                "Policy exclusion: temporal_leakage_check flagged this datetime column as a "
                                "critical post-event field (only known after the outcome); excluded from "
                                "modeling before feature engineering."
                            ),
                        )
                    )

    # 3. a name-based target proxy whose single-feature score is near-perfect (>= the screen's "high")
    proxies = {
        row.get("column")
        for _, out in _outputs(state, paths, "target_proxy_names")
        for row in out.get("rows") or []
    }
    for oid, out in screens:
        high = out.get("high_threshold")
        for i, row in enumerate(out.get("rows") or []):
            score = row.get("cv_score")
            if row.get("column") in proxies and high is not None and score is not None and score >= high:
                found.append(
                    PolicyExclusion(
                        column=row["column"],
                        kind="target_proxy_leakage",
                        tool="single_feature_leakage_screen",
                        output_id=oid,
                        evidence_field=f"rows[{i}].cv_score",
                        rationale=(
                            "Policy exclusion: the column's name looks like a target proxy and "
                            f"single_feature_leakage_screen scores it near-perfect alone (CV score "
                            f"{{{{ref:{oid}.rows[{i}].cv_score}}}}); excluded from modeling before feature "
                            "engineering."
                        ),
                    )
                )

    # 4. identifiers and constants: no honest signal; excluding them keeps repeated runs consistent
    for oid, out in _outputs(state, paths, "id_like_columns"):
        for i, issue in enumerate(out.get("issues") or []):
            for col in issue.get("columns") or []:
                found.append(
                    PolicyExclusion(
                        column=col,
                        kind="id_like",
                        tool="id_like_columns",
                        output_id=oid,
                        evidence_field=f"issues[{i}].metrics.unique_ratio",
                        rationale=(
                            "Policy exclusion: id_like_columns marks this column as an identifier "
                            f"({{{{ref:{oid}.issues[{i}].metrics.unique_ratio|pct}}}} unique values); "
                            "identifiers carry no generalizable signal."
                        ),
                    )
                )
    for oid, out in _outputs(state, paths, "constant_and_near_constant"):
        for i, issue in enumerate(out.get("issues") or []):
            if issue.get("kind") != "constant_column":
                continue
            for col in issue.get("columns") or []:
                found.append(
                    PolicyExclusion(
                        column=col,
                        kind="constant",
                        tool="constant_and_near_constant",
                        output_id=oid,
                        evidence_field=f"issues[{i}].kind",
                        rationale=(
                            "Policy exclusion: constant_and_near_constant shows this column has a single "
                            "value; it carries no signal."
                        ),
                    )
                )
    return found


def policy_exclusions(state: RunState, paths: RunPaths) -> list[PolicyExclusion]:
    """Every column policy excludes, one entry per column (leakage kinds win over structural ones)."""
    skip = {state.dataset.target, state.dataset.time_column}
    known = {c.name for c in state.dataset.columns}
    best: dict[str, PolicyExclusion] = {}
    for cand in _candidates(state, paths):
        if cand.column in skip or cand.column not in known:
            continue
        cur = best.get(cand.column)
        if cur is None or _PRIORITY.index(cand.kind) < _PRIORITY.index(cur.kind):
            best[cand.column] = cand
    return list(best.values())


def mandatory_exclusions(state: RunState, paths: RunPaths) -> list[PolicyExclusion]:
    """The leakage subset: columns that must not be modeled unless an explicit ``override_keep`` says so."""
    return [p for p in policy_exclusions(state, paths) if p.mandatory]


def apply_policy_exclusions(state: RunState, paths: RunPaths) -> list[PolicyExclusion]:
    """Record a ``policy`` Decision for every policy-excluded column that has none yet. Idempotent.
    Returns the exclusions that were newly recorded."""
    have = {d.column for d in state.decisions if d.agent == "policy" and d.action == "exclude_column"}
    added: list[PolicyExclusion] = []
    for p in policy_exclusions(state, paths):
        if p.column in have:
            continue
        state.decisions.append(
            Decision(
                id=f"D{len(state.decisions) + 1}",
                agent="policy",
                action="exclude_column",
                column=p.column,
                rationale=p.rationale,
                evidence=[EvidenceRef(output_id=p.output_id, field=p.evidence_field)],
                auto_approved=True,
                status="approved",
            )
        )
        added.append(p)
    if added:
        logger.info("policy excluded %d column(s): %s", len(added), ", ".join(p.column for p in added))
    return added
