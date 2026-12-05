"""Autopilot: the whole pipeline as a fixed, deterministic recipe. No LLM, no API key, no cost.

The graph, the tool batteries, the leakage policy, the checklists, the final evaluation and the report are the
SAME code the AI agents run through. The only difference is who "answers" at the end of each turn: instead of an
LLM, ``AutopilotRuntime.run_turn`` calls a template writer for that submission, which reads the saved tool
outputs and fills in the same Pydantic model an agent would submit. The submission then goes through the same
deterministic validator, so autopilot prose obeys the same rules (numbers only as ``{{ref:...}}`` placeholders).

The recipe: profile -> quality / leakage battery -> policy exclusions (leaky, identifier-like, constant) ->
plain FeatureSpec -> baseline + four model families (linear, random forest, LightGBM, XGBoost) -> validation
curves with the one-standard-error rule -> Optuna (``limits.tuning.agent_max_trials``, 15) -> SHAP ->
threshold / calibration -> critic checklists -> final evaluation -> template report.

What it cannot do, by design: reason about what a column MEANS. A column that is only known after the outcome
but is not near-perfect on its own (``duration`` in bank-marketing) is not caught.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

from dsagent.agents.auditor import AuditReport
from dsagent.agents.auditor import FindingDraft as AuditFinding
from dsagent.agents.clustering import (
    SEGMENT_TEXT_LIMIT,
    ClusterReport,
    SegmentDraft,
    SegmentReport,
    cluster_fallback_summary,
)
from dsagent.agents.common import THRESHOLD_SOURCE, FindingDraft, load_tool_output
from dsagent.agents.critic import CriticVerdict
from dsagent.agents.explainer import Explanation
from dsagent.agents.feature_engineer import FeatureChoice
from dsagent.agents.model_builder import ModelingReport
from dsagent.agents.principal import (
    DecisionDraft,
    DraftStep,
    PlanDraft,
    ReportNarrative,
    ReviewDraft,
    report_facts,
)
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult, call_tool
from dsagent.core.context import ToolContext
from dsagent.core.plan import CLUSTERING_CHAIN
from dsagent.core.state import SEVERITY_ORDER, EvidenceRef, StepKind
from dsagent.tools.critique import goal_target_status
from dsagent.tools.policy import policy_exclusions

logger = logging.getLogger("dsagent.agents.autopilot")

AUTOPILOT_PROFILE = "autopilot"
AUTOPILOT_LABEL = "Autopilot — no AI reasoning"

QUALITY_TOOL_ORDER: tuple[str, ...] = (
    "single_feature_leakage_screen",
    "temporal_leakage_check",
    "target_proxy_names",
    "duplicates",
    "id_like_columns",
    "constant_and_near_constant",
    "high_cardinality",
    "outliers",
    "type_inconsistencies",
)
LEAK_TOOLS = {"single_feature_leakage_screen", "temporal_leakage_check", "target_proxy_names"}
ISSUE_TITLES = {
    "single_feature_leakage_screen": "A single column nearly gives away the answer",
    "temporal_leakage_check": "A date column looks like it is recorded after the outcome",
    "target_proxy_names": "A column name looks like a copy of the target",
    "duplicates": "Repeated rows",
    "id_like_columns": "Identifier column",
    "constant_and_near_constant": "Column that hardly ever changes",
    "high_cardinality": "Column with very many distinct values",
    "outliers": "Extreme values",
    "type_inconsistencies": "Mixed or inconsistent value types",
    "target_distribution": "Target balance",
}
MAX_AUDIT_FINDINGS = 12
METRIC_WORDS = {
    "roc_auc": "AUC (how well it ranks cases; one is perfect, one half is a coin flip)",
    "pr_auc": "average precision (one is perfect)",
    "f1": "F1 score (one is perfect)",
    "macro_f1": "F1 score averaged over the classes (one is perfect)",
    "accuracy": "accuracy (share of rows it gets right)",
    "log_loss": "log loss (lower is better)",
    "rmse": "RMSE, a typical size of a miss (lower is better)",
    "mae": "average size of a miss (lower is better)",
    "r2": "R squared (share of the variation explained; one is perfect)",
}


# ======================================================================================================
# helpers
# ======================================================================================================
def ref(oid: str, path: str, fmt: str | None = None) -> str:
    return "{{ref:" + f"{oid}.{path}" + (f"|{fmt}" if fmt else "") + "}}"


def ev(oid: str, path: str) -> EvidenceRef:
    return EvidenceRef(output_id=oid, field=path)


class _Run:
    """The saved tool outputs of the run, newest first, limited to the current pass."""

    def __init__(self, runtime: AgentRuntime, ctx: ToolContext) -> None:
        self.state, self.ctx = runtime.state, ctx

    def all(self, tool: str, *, current_pass: bool = False) -> list[tuple[str, dict[str, Any]]]:
        start = self.state.pass_start() if current_pass else 0
        return [
            (r.output_id, load_tool_output(self.ctx, r.output_id))
            for r in self.state.tool_calls[start:]
            if r.tool == tool and r.ok
        ]

    def last(self, tool: str) -> tuple[str, dict[str, Any]] | None:
        got = self.all(tool)
        return got[-1] if got else None


def _cols(columns: list[str], limit: int = 4) -> str:
    shown = ", ".join(columns[:limit])
    return shown + (" and others" if len(columns) > limit else "")


def _title(base: str, columns: list[str]) -> str:
    return (f"{base}: {_cols(columns)}" if columns else base)[:140]


# ======================================================================================================
# one writer per submission
# ======================================================================================================
def write_plan(run: _Run) -> PlanDraft:
    """The fixed plan. The target is the user's; without one, only a column the goal text NAMES is accepted."""
    state = run.state
    if state.is_clustering:
        return PlanDraft(
            steps=[DraftStep(kind=k, rationale="Fixed autopilot recipe.") for k in CLUSTERING_CHAIN],
            notes=["Autopilot: a fixed recipe with no AI reasoning."],
        )
    target, questions = None, []
    if state.goal.target is None:
        named = [
            c.name for c in state.dataset.columns
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(c.name)}(?![A-Za-z0-9_])", state.goal.text, re.IGNORECASE)
        ]  # fmt: skip
        if len(named) == 1:
            target = named[0]
        else:
            questions = ["Which column should be predicted? Autopilot does not guess a target."]
    got = run.last("list_metrics_for_task")
    return PlanDraft(
        target=target,
        metric=got[1].get("default_metric") if got else None,
        steps=[
            DraftStep(kind=k, rationale="Fixed autopilot recipe.") for k in StepKind if k != StepKind.cluster
        ],
        questions=questions,
        notes=["Autopilot: a fixed recipe with no AI reasoning."],
    )


def _issue_findings(run: _Run, tools: tuple[str, ...]) -> list[AuditFinding]:
    """One finding per leakage issue; one per (tool, kind) for everything else. Text = the tool's own message."""
    known = {c.name for c in run.state.dataset.columns}
    groups: dict[tuple[str, str], list[tuple[str, int, dict[str, Any]]]] = {}
    for tool in tools:
        got = run.last(tool)
        if got is None:
            continue
        oid, out = got
        for i, issue in enumerate(out.get("issues") or []):
            key = (tool, f"{issue['kind']}:{i}" if tool in LEAK_TOOLS else issue["kind"])
            groups.setdefault(key, []).append((oid, i, issue))
    found: list[AuditFinding] = []
    for (tool, _), items in groups.items():
        items.sort(key=lambda x: -SEVERITY_ORDER[x[2]["severity"]])
        oid, i, first = items[0]
        columns = list(dict.fromkeys(c for _, _, it in items for c in it.get("columns") or [] if c in known))
        leak = tool in LEAK_TOOLS and bool(columns)
        detail = ref(oid, f"issues[{i}].message")
        others = [c for c in columns if c not in (first.get("columns") or [])]
        if others:
            detail += f" The same applies to: {_cols(others, 8)}."
        found.append(
            AuditFinding(
                category="leakage" if leak else "profile" if tool == "target_distribution" else "quality",
                severity=first["severity"],
                title=_title(ISSUE_TITLES.get(tool, tool.replace("_", " ")), columns),
                detail=detail[:700],
                columns=columns,
                evidence=[ev(o, f"issues[{j}].severity") for o, j, _ in items[:4]],
            )
        )
    found.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.category != "leakage"))
    return found[:MAX_AUDIT_FINDINGS]


def write_audit(run: _Run) -> AuditReport:
    # which step is this? the one whose tools ran last
    quality = any(run.last(t) for t in QUALITY_TOOL_ORDER)
    if not quality:
        oid, _ = run.last("profile_dataset")  # type: ignore[misc]
        findings = [
            AuditFinding(
                category="profile",
                severity="info",
                title="What the data looks like",
                detail=ref(oid, "summary"),
                evidence=[ev(oid, "summary")],
            )
        ]
        findings += _issue_findings(run, ("target_distribution",))
        return AuditReport(findings=findings[:MAX_AUDIT_FINDINGS])
    findings = _issue_findings(run, QUALITY_TOOL_ORDER)
    if not findings:
        got = next(g for t in QUALITY_TOOL_ORDER if (g := run.last(t)))
        findings = [
            AuditFinding(
                category="quality",
                severity="info",
                title="No data-quality or leakage problem was flagged",
                detail=ref(got[0], "summary"),
                evidence=[ev(got[0], "summary")],
            )
        ]
    return AuditReport(findings=findings)


def write_review(run: _Run) -> ReviewDraft:
    """The policy has already excluded leaky, identifier-like and constant columns. The only rule added here:
    a column in a CRITICAL finding that the policy did not cover is excluded too."""
    state = run.state
    done = set(state.policy_excluded_columns()) | {state.dataset.target, state.dataset.time_column}
    decisions: list[DecisionDraft] = []
    for f in state.findings:
        if f.severity != "critical":
            continue
        for column in f.columns:
            if column in done:
                continue
            done.add(column)
            decisions.append(
                DecisionDraft(
                    action="exclude_column",
                    column=column,
                    rationale="Autopilot rule: a critical check flagged this column, so it is not used.",
                    finding_ids=[f.id],
                    evidence=list(f.evidence[:2]),
                )
            )
    return ReviewDraft(decisions=decisions[:20])


def write_features(run: _Run) -> FeatureChoice:
    oid, _ = run.last("evaluate_feature_set_cv")  # type: ignore[misc]
    return FeatureChoice(
        chosen_spec_id=None,
        findings=[
            FindingDraft(
                severity="info",
                title="Plain features are used",
                detail="Autopilot does not invent new features: missing values, categories and dates are handled "
                f"by the standard defaults. {ref(oid, 'summary')}",
                evidence=[ev(oid, "summary")],
            )
        ],
    )


def _winner_finding(run: _Run) -> FindingDraft:
    oid, _ = run.last("leaderboard")  # type: ignore[misc]
    return FindingDraft(
        severity="info",
        title="Model comparison",
        detail=f"{ref(oid, 'selection_reason')} The do-nothing baseline scores {ref(oid, 'dummy_mean')} and the "
        f"best model is {ref(oid, 'best_margin_over_dummy')} better.",
        evidence=[ev(oid, "selected_family"), ev(oid, "dummy_mean")],
    )


def _overfit_finding(run: _Run) -> FindingDraft:
    oid, out = run.last("overfit_gap")  # type: ignore[misc]
    return FindingDraft(
        severity="medium" if out.get("severity") in ("high", "severe") else "info",
        title="Overfitting check of the selected model",
        detail=ref(oid, "explanation"),
        evidence=[ev(oid, "severity")],
    )


def _decision_findings(run: _Run, since: int) -> list[FindingDraft]:
    state = run.state
    ran = {r.tool: r.output_id for r in state.tool_calls[since:] if r.ok}
    out: list[FindingDraft] = []
    if "threshold_analysis" in ran:
        oids = [r.output_id for r in state.tool_calls[since:] if r.ok and r.tool == "threshold_analysis"]
        parts, evidence, unmet = [], [], False
        for oid in oids[:3]:
            o = load_tool_output(run.ctx, oid)
            if o.get("target_kind"):
                met = bool(o.get("target_met"))
                unmet |= not met
                fmt = "round2" if o["target_kind"] == "f1" else "pct"
                parts.append(
                    f"The {o['target_kind']} target of {ref(oid, 'target_value', fmt)} is "
                    f"{'met' if met else 'NOT met'} at threshold {ref(oid, 'recommended.threshold', 'round2')}."
                )
                evidence.append(ev(oid, "target_met"))
            parts.append(ref(oid, "summary"))
            evidence.append(ev(oid, "recommended.threshold"))
        out.append(
            FindingDraft(
                severity="medium" if unmet else "info",
                title="Goal target and decision threshold"
                if any("target" in p for p in parts)
                else "Suggested decision threshold",
                detail=" ".join([*parts, THRESHOLD_SOURCE])[:700],
                evidence=evidence[:6],
            )
        )
    if "calibration_check" in ran:
        oid = ran["calibration_check"]
        o = load_tool_output(run.ctx, oid)
        out.append(
            FindingDraft(
                severity="low" if o.get("verdict") == "poorly_calibrated" else "info",
                title="Calibration of the probabilities",
                detail=ref(oid, "summary"),
                evidence=[ev(oid, "verdict")],
            )
        )
    return out


def _since(run: _Run, tool: str) -> int:
    """Index in ``tool_calls`` of the first (``validation_curve``) or last (``baseline``) call that started the
    current Model Builder battery."""
    hits = [
        i
        for i, r in enumerate(run.state.tool_calls)
        if r.tool == tool and r.ok and i >= run.state.pass_start()
    ]
    if not hits:
        return run.state.pass_start()
    return hits[0] if tool == "validation_curve" else hits[-1]


def write_modeling(run: _Run) -> ModelingReport:
    since = _since(run, "baseline")
    return ModelingReport(
        findings=[_winner_finding(run), _overfit_finding(run), *_decision_findings(run, since)][:5]
    )


def write_tuning(run: _Run) -> ModelingReport:
    since = _since(run, "validation_curve")
    findings: list[FindingDraft] = []
    curves = [
        (r.output_id, load_tool_output(run.ctx, r.output_id))
        for r in run.state.tool_calls[since:]
        if r.ok and r.tool == "validation_curve"
    ]
    if curves:
        text = " ".join(
            f"For {o['param']}, use {ref(oid, 'recommendation.recommended_value')}." for oid, o in curves
        )
        findings.append(
            FindingDraft(
                severity="info",
                title="Recommended settings (one-standard-error rule)",
                detail=f"{text} Each is the simplest value within one standard error of the best score.",
                evidence=[ev(oid, "recommendation.recommended_value") for oid, _ in curves],
            )
        )
    got = run.last("optuna_search")
    if got:
        findings.append(
            FindingDraft(
                severity="info",
                title="Automatic settings search",
                detail=f"{ref(got[0], 'summary')} That best score is optimistic: it is the best of several tries "
                "on the same folds.",
                evidence=[ev(got[0], "best_cv_mean")],
            )
        )
    winner, overfit = _winner_finding(run), _overfit_finding(run)
    findings.append(
        FindingDraft(
            severity=overfit.severity,
            title="Model carried forward",
            detail=f"{winner.detail} {overfit.detail}"[:700],
            evidence=[*winner.evidence, *overfit.evidence],
        )
    )
    findings += _decision_findings(run, since)
    return ModelingReport(findings=findings[:5])


# ---- clustering ----
def write_clustering(run: _Run) -> ClusterReport:
    res = run.state.clustering
    assert res is not None
    rid = res.recommend_output_id
    findings = [
        FindingDraft(
            severity="info" if res.meaningful else "medium",
            title="Segments found" if res.meaningful else "No meaningful segments",
            detail=ref(rid, "reason"),
            evidence=[ev(rid, "verdict")],
        )
    ]
    if res.hdbscan_output_id:
        findings.append(
            FindingDraft(
                severity="info",
                title="Cross-check with a density method",
                detail=ref(res.hdbscan_output_id, "summary"),
                evidence=[ev(res.hdbscan_output_id, "summary")],
            )
        )
    return ClusterReport(findings=findings)


def _words(column: str) -> str:
    return column if re.search(r"\d", column) else column.replace("_", " ")


def segment_name(distinguishing: list[dict[str, Any]]) -> str:
    """A name made of the two strongest differences: "High annual spend, mostly premium"."""
    parts = []
    for d in distinguishing[:2]:
        if d["kind"] == "numeric":
            parts.append(f"{'high' if d['direction'] == 'higher' else 'low'} {_words(d['column'])}")
        else:
            value = str(d["value"])
            if re.search(r"\d", value):
                value = f"one {_words(d['column'])} group"
            lead = "mostly" if d["cluster_value"] >= 0.5 else "more" if d["direction"] == "more" else "fewer"
            if d["direction"] == "less":
                lead = "fewer"
            parts.append(f"{lead} {value}")
    text = ", ".join(parts) or "close to average"
    return (text[0].upper() + text[1:])[:56]


def write_segments(run: _Run) -> SegmentReport:
    res = run.state.clustering
    assert res is not None
    if res.profile_output_id is None:
        rid = res.recommend_output_id
        return SegmentReport(
            findings=[
                FindingDraft(
                    severity="medium",
                    title="Treat the rows as one group",
                    detail=f"{ref(rid, 'reason')} Segments drawn from this data would not repeat on new data.",
                    evidence=[ev(rid, "verdict")],
                )
            ]
        )
    oid, out = res.profile_output_id, load_tool_output(run.ctx, res.profile_output_id)
    segments: list[SegmentDraft] = []
    seen: dict[str, int] = {}
    for c in out["clusters"]:
        n = c["cluster"]
        base = f"clusters[cluster={n}]"
        sentences = []
        for i, d in enumerate(c["distinguishing"][:3]):
            p = f"{base}.distinguishing[{i}]"
            if d["kind"] == "numeric":
                sentences.append(
                    f"{d['direction']} {d['column']} ({ref(oid, p + '.cluster_value', 'round2')} against "
                    f"{ref(oid, p + '.overall_value', 'round2')} on average)"
                )
            else:
                sentences.append(
                    f"{d['column']} is {ref(oid, p + '.value')} for {ref(oid, p + '.cluster_value', 'pct')} of them "
                    f"({ref(oid, p + '.overall_value', 'pct')} overall)"
                )
        detail = f"{ref(oid, base + '.share', 'pct')} of the rows."
        for i, sentence in enumerate(sentences):  # whole sentences only: a cut placeholder is a bare number
            lead = " Compared with the average: " if i == 0 else " Also "
            if len(detail) + len(lead) + len(sentence) + 1 <= SEGMENT_TEXT_LIMIT:
                detail += f"{lead}{sentence}."
        name = segment_name(c["distinguishing"])
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({chr(ord('A') + seen[name] - 1)})"
        segments.append(
            SegmentDraft(cluster=n, name=name, description=detail, evidence=[ev(oid, base + ".share")])
        )
    rid = res.recommend_output_id
    return SegmentReport(
        segments=segments,
        findings=[
            FindingDraft(
                severity="info",
                title="What the segments are",
                detail="Each segment is named after its two largest differences from the average row. "
                f"{ref(rid, 'reason')}",
                evidence=[ev(rid, "k")],
            )
        ],
    )


def write_cluster_report_text(run: _Run) -> ReportNarrative:
    state, ctx = run.state, run.ctx
    res = state.clustering
    assert res is not None
    summary = cluster_fallback_summary(state, ctx)
    excluded = state.excluded_columns()
    if excluded:
        summary += f" Left out of the comparison: {_cols(excluded, 5)}."
    return ReportNarrative(
        executive_summary=summary[:1600],
        limitations="No AI reasoning: only statistical checks. Segments describe similarity, not causes.",
        next_steps=(
            ["Check with someone who knows these customers whether each segment makes sense."]
            if res.meaningful
            else ["Collect columns that describe behaviour (what, how often, how much) and try again."]
        ),
    )


def write_explanation(run: _Run) -> Explanation | SegmentReport:
    if run.state.is_clustering:
        return write_segments(run)
    oid, out = run.last("shap_global")  # type: ignore[misc]
    names = [f"features[{i}].feature" for i in range(min(3, len(out.get("features") or [])))]
    top = ", ".join(ref(oid, n) for n in names)
    findings = [
        FindingDraft(
            severity="info",
            title="What drives the predictions",
            detail=f"The inputs the model relies on most are {top}. The first carries "
            f"{ref(oid, 'features[0].share', 'pct')} of the influence and the top three together "
            f"{ref(oid, 'top3_share', 'pct')}. This shows what the model uses, not what causes the outcome.",
            evidence=[ev(oid, "features[0].share"), ev(oid, "top3_share")],
        )
    ]
    got = run.last("shap_local")
    if got:
        findings.append(
            FindingDraft(
                severity="info",
                title="Example predictions",
                detail=ref(got[0], "summary"),
                evidence=[ev(got[0], "summary")],
            )
        )
    return Explanation(findings=findings)


def write_critique(run: _Run) -> CriticVerdict:
    results = {}
    for tool in ("verify_numbers", "leakage_checklist", "methodology_checklist", "cluster_checklist"):
        if (tool == "cluster_checklist") != run.state.is_clustering and tool != "verify_numbers":
            results[tool] = None
            continue
        results[tool] = run.last(tool)
    present = {k: v for k, v in results.items() if v}
    critical = [
        (oid, c) for oid, o in present.values() for c in o["checks"] if not c["passed"] and c["critical"]
    ]
    advisory = [
        (oid, c) for oid, o in present.values() for c in o["checks"] if not c["passed"] and not c["critical"]
    ]
    findings = [
        FindingDraft(
            severity="info",
            title="Automatic checklists",
            detail=" ".join(ref(oid, "summary") for oid, _ in present.values()),
            evidence=[ev(oid, "passed") for oid, _ in present.values()],
        )
    ]
    meth = results["methodology_checklist"]
    if meth and any(c["id"] == "goal_targets_met" for c in meth[1]["checks"]):
        path = "checks[id=goal_targets_met].detail"
        findings.append(
            FindingDraft(
                severity="info",
                title="Targets stated in the goal",
                detail=ref(meth[0], path),
                evidence=[ev(meth[0], path)],
            )
        )
    for oid, c in [*critical, *advisory][:3]:
        path = f"checks[id={c['id']}].detail"
        findings.append(
            FindingDraft(
                severity="critical" if c["critical"] else "low",
                title="A check failed" if c["critical"] else "A caution from the checklists",
                detail=ref(oid, path),
                evidence=[ev(oid, path)],
            )
        )
    if critical:
        oid, c = critical[0]
        return CriticVerdict(
            verdict="block", reason=ref(oid, f"checks[id={c['id']}].detail"), findings=findings[:5]
        )
    return CriticVerdict(verdict="sign_off", reason="No critical check failed.", findings=findings[:5])


def write_report_text(run: _Run) -> ReportNarrative:
    """The report's prose, from templates: plain English, every number a placeholder."""
    state, ctx = run.state, run.ctx
    if state.is_clustering:
        return write_cluster_report_text(run)
    f = {label: ph for label, ph, _ in report_facts(state, ctx)}
    v = {label: value for label, _, value in report_facts(state, ctx)}
    target = state.dataset.target
    metric = METRIC_WORDS.get(str(v.get("primary metric")), "the chosen score")
    s = [
        f"We built a model that predicts {target}. The best one was {f.get('selected model family', 'selected')}, "
        f"scored by {metric}."
    ]
    if "held-out test score" in f:
        s.append(
            f"In practice tests on the training data it scored {f['cross-validated score (train)']}; on test data "
            f"it had never seen, used only once, it scored {f['held-out test score']}"
            + (
                f" (always guessing scores {f['dummy baseline score (CV)']})."
                if "dummy baseline score (CV)" in f
                else "."
            )
        )
        s.append(
            "The two scores agree, so the result looks trustworthy."
            if v.get("test within CV noise")
            else "The two scores differ more than normal variation, so treat the result with caution."
        )
    assert ctx.paths is not None
    kinds = {p.column: p.kind for p in policy_exclusions(state, ctx.paths)}
    excluded = state.excluded_columns()
    leaky = [c for c in excluded if kinds.get(c) not in ("id_like", "constant")]
    empty = [c for c in excluded if kinds.get(c) in ("id_like", "constant")]
    if leaky:
        s.append(f"Left out because they give away the answer: {_cols(leaky, 5)}.")
    if empty:
        s.append(f"Left out because they are identifiers or never change: {_cols(empty, 5)}.")
    if not excluded:
        s.append("No column had to be left out.")
    if "most important feature" in f:
        s.append(
            f"The input that matters most is {f['most important feature']} "
            f"({f.get('share of importance, top feature (use |pct)', '')} of the influence)."
        )
    for g in goal_target_status(state, ctx.paths):
        if g.output_id is None:
            continue
        fmt = "round2" if g.metric == "f1" else "pct"
        want = f"Your {g.metric} target of {ref(g.output_id, 'target_value', fmt)}"
        if g.status == "met":
            s.append(
                f"{want} can be met by flagging rows scoring at least "
                f"{ref(g.output_id, 'recommended.threshold', 'round2')} (recall "
                f"{ref(g.output_id, 'recommended.recall', 'pct')}, precision "
                f"{ref(g.output_id, 'recommended.precision', 'pct')})."
            )
        else:
            s.append(f"{want} is NOT met by any threshold.")
    summary = ""
    for sentence in s:  # whole sentences only, within the narrative's length limit
        if len(summary) + len(sentence) + 1 <= 1600:
            summary = f"{summary} {sentence}".strip()
    limits = "No AI reasoning: only statistical checks. Confirm every input is known when you predict."
    if any(r.tool == "threshold_analysis" and r.ok for r in state.tool_calls):
        limits += " " + THRESHOLD_SOURCE
    steps = ["Check that the most important inputs would really be available at the moment of prediction."]
    if excluded:
        steps.append("Ask whoever owns the data how the excluded columns are recorded.")
    steps.append("Use the AI agents mode to have the meaning of each column reviewed.")
    return ReportNarrative(executive_summary=summary, limitations=limits[:500], next_steps=steps)


WRITERS: dict[str, Callable[[_Run], Any]] = {
    "submit_plan": write_plan,
    "submit_audit": write_audit,
    "submit_review": write_review,
    "submit_features": write_features,
    "submit_clustering": write_clustering,
    "submit_modeling": write_modeling,
    "submit_tuning": write_tuning,
    "submit_explanation": write_explanation,
    "submit_critique": write_critique,
    "submit_report_text": write_report_text,
}


# ======================================================================================================
# the runtime
# ======================================================================================================
class AutopilotRuntime(AgentRuntime):
    """An ``AgentRuntime`` whose turns are answered by the template writers above. Never calls the LLM."""

    reads_playbooks = False

    def run_turn(
        self,
        spec: AgentSpec,
        *,
        step: str,
        task: str,
        ctx: ToolContext,
        submission: Submission,
        tools: Any = None,
        fixed_args: Any = None,
        arg_hook: Any = None,
    ) -> TurnResult:
        t0 = time.perf_counter()
        self.load_playbooks_for(spec, step, ctx)  # records which ones apply to this run
        writer = WRITERS[submission.name]
        run = _Run(self, ctx)
        if submission.name == "submit_plan" and not self.state.is_clustering:
            # the planning turn is the one place an agent drives a tool itself: record the metric choices
            if self.state.dataset.task_type:
                call_tool(ctx, spec, "list_metrics_for_task", task_type=self.state.dataset.task_type)
        draft = writer(run)
        problems = submission.validate(draft) if submission.validate else []
        error = "; ".join(problems)[:600] or None
        if error:
            logger.error("autopilot %s was rejected: %s", submission.name, error)
        self.tracer.event(
            "submit", agent=spec.name, step=step, name=submission.name, ok=not problems, error=error
        )
        self.tracer.event(
            "turn",
            agent=spec.name,
            step=step,
            ok=not problems,
            stop_reason="submitted" if not problems else "max_errors",
            seconds=round(time.perf_counter() - t0, 3),
            n_llm_calls=0,
            n_tool_calls=0,
        )
        if problems:
            return TurnResult(ok=False, stop_reason="max_errors", error=error, n_errors=len(problems))
        return TurnResult(ok=True, stop_reason="submitted", submitted=draft)
