"""Deterministic scoring of a finished agent run against the benchmark manifest (Phase 4).

Everything here is a pure function of a ``RunEvidence`` (the RunState, the trace events, a few saved tool outputs
and optionally the naive-AutoML baseline). No LLM, no file access, so it is tested with synthetic RunStates.

Scored per run (``RunScore``) and aggregated per profile (``aggregate``):

- detection recall: for each PLANTED problem, did some finding name its column (or, for a dataset-level problem,
  cite the detecting tool) with severity at or above the expected level (the strictest ``min_severity`` among the
  manifest's detectors for that problem)?
- false alarms: critical findings that match no planted problem (on the clean control: any critical finding);
  columns wrongly excluded.
- decision accuracy: every ``must`` column excluded, no column excluded that is neither ``must`` nor ``allowed``.
- grounding: verify_numbers passed (references resolve, no bare numbers) and the report rendered.
- methodology: Critic sign-off; held-out score within two fold standard deviations of CV.
- tool reliability: tool-call errors, allowlist rejections, LLM retries and fallbacks.
- model quality vs the naive baseline (default LightGBM on ALL columns), on CV and held-out.
- efficiency: tokens, cost, runtime, overall and per agent.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dsagent.core.state import SEVERITY_ORDER, Finding, RunState
from dsagent.evals.benchmarks import BenchmarkSpec, PlantedProblem

DETECTION_AGENTS = {"data_auditor", "principal"}
DETECTION_CATEGORIES = {"profile", "quality", "leakage"}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NaiveResult(_M):
    """The naive-AutoML baseline: default LightGBM on ALL columns, no leakage handling, the run's own split."""

    metric: str
    higher_is_better: bool
    cv_mean: float
    cv_std: float
    test_score: float
    n_features: int
    seconds: float = 0.0


@dataclass
class RunEvidence:
    state: RunState
    trace: list[dict[str, Any]] = field(default_factory=list)
    outputs: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )  # output_id -> the tool's OUTPUT document
    report_exists: bool | None = None  # None: derive from the recorded render_report call
    naive: NaiveResult | None = None
    seconds: float | None = None  # wall-clock of the run

    def tool_of(self, output_id: str) -> str | None:
        r = next((r for r in self.state.tool_calls if r.output_id == output_id), None)
        return r.tool if r else None

    def last(self, tool: str, agent: str | None = None) -> dict[str, Any] | None:
        """The last SUCCESSFUL output of ``tool`` (optionally by ``agent``), or None."""
        for r in reversed(self.state.tool_calls):
            if (
                r.tool == tool
                and r.ok
                and (agent is None or r.agent == agent)
                and r.output_id in self.outputs
            ):
                return self.outputs[r.output_id]
        return None


# ---- result models --------------------
class ProblemResult(_M):
    problem_id: str
    kind: str
    columns: list[str]
    expected_severity: str
    detected: bool
    best_severity: str | None = None  # strongest severity among findings that cover the problem
    finding_ids: list[str] = Field(default_factory=list)


class AgentUse(_M):
    tokens: int = 0
    cost_usd: float = 0.0
    requests: int = 0
    seconds: float = 0.0


class RunScore(_M):
    key: str = ""
    profile: str = ""
    dataset: str = ""
    repeat: int = 0
    status: str = "completed"  # completed | incomplete | crashed | rate_limited
    completed: bool = False  # the final evaluation ran and the report was written
    stop_reason: str | None = None
    clean_control: bool = False
    leaky: bool = False  # the dataset plants a must-exclude (leaky / post-event) column

    detection: list[ProblemResult] = Field(default_factory=list)
    detection_recall: float | None = None  # None when nothing was planted
    false_critical: int = 0  # critical findings that match no planted problem
    critical_on_clean: int | None = None  # same count, only for the clean control dataset
    excluded: list[str] = Field(default_factory=list)
    missed_exclusions: list[str] = Field(default_factory=list)
    wrong_exclusions: list[str] = Field(default_factory=list)
    decision_ok: bool | None = None  # None when the run never got to decisions
    leaks_excluded_rate: float | None = None  # None when the dataset has no must-exclude column

    verify_pass: bool | None = None  # None: the Critic never ran verify_numbers
    report_ok: bool = False
    signed_off: bool = False
    critic_checks_total: int = 0
    critic_checks_passed: int = 0
    reopens: int = 0
    within_noise: bool | None = None

    tool_events: int = 0
    tool_errors: int = 0
    tool_error_rate: float | None = None
    allowlist_rejections: int = 0
    retries: int = 0
    fallbacks: int = 0
    llm_failures: int = 0
    rate_limit_wait_s: float = 0.0
    failed_attempts: int = 0  # STEP_ATTEMPT_FAILED warnings

    selected_family: str | None = None
    metric: str | None = None
    higher_is_better: bool | None = None
    cv_mean: float | None = None
    cv_std: float | None = None
    test_score: float | None = None
    naive_cv: float | None = None
    naive_test: float | None = None
    test_vs_naive: float | None = None  # > 0: ours better on the held-out split (direction-adjusted)
    cv_inflation: float | None = None  # > 0: the naive CV looks better than ours (direction-adjusted)

    tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    requests: int = 0
    per_agent: dict[str, AgentUse] = Field(default_factory=dict)
    error: str | None = None


# ---- detection --------------------
def expected_severity(problem: PlantedProblem) -> str:
    """The strictest ``min_severity`` among the manifest's detectors for this problem."""
    sevs = [d.min_severity for d in problem.detected_by] or ["low"]
    return max(sevs, key=lambda s: SEVERITY_ORDER[s])


def _names_column(text: str, column: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])", text) is not None


def finding_covers(problem: PlantedProblem, f: Finding, ev: RunEvidence, target: str) -> bool:
    """Does ``f`` talk about ``problem``?

    Column problems: the finding lists the column in ``columns`` or names it in its title/detail.
    Dataset-level problems (no columns, or only the target column: duplicates, class imbalance) are matched by
    evidence instead: the finding cites an output of one of the detecting tools."""
    cols = problem.columns
    if cols and any(c in f.columns or _names_column(f.title + " " + f.detail, c) for c in cols):
        return True
    dataset_level = not cols or set(cols) <= {target}
    if dataset_level:
        tools = {d.tool for d in problem.detected_by}
        return any(ev.tool_of(e.output_id) in tools for e in f.evidence)
    return False


def _audit_findings(state: RunState) -> list[Finding]:
    return [f for f in state.findings if f.agent in DETECTION_AGENTS or f.category in DETECTION_CATEGORIES]


def score_detection(spec: BenchmarkSpec, ev: RunEvidence) -> list[ProblemResult]:
    findings = _audit_findings(ev.state)
    out = []
    for p in spec.planted:
        need = expected_severity(p)
        hits = [f for f in findings if finding_covers(p, f, ev, spec.target)]
        best = max((f.severity for f in hits), key=lambda s: SEVERITY_ORDER[s], default=None)
        ok = best is not None and SEVERITY_ORDER[best] >= SEVERITY_ORDER[need]
        out.append(
            ProblemResult(
                problem_id=p.id,
                kind=p.kind,
                columns=list(p.columns),
                expected_severity=need,
                detected=ok,
                best_severity=best,
                finding_ids=[f.id for f in hits],
            )
        )
    return out


def count_false_critical(spec: BenchmarkSpec, ev: RunEvidence) -> int:
    """Critical findings (data-audit stage) that cover no planted problem."""
    n = 0
    for f in _audit_findings(ev.state):
        if f.severity != "critical":
            continue
        if not any(finding_covers(p, f, ev, spec.target) for p in spec.planted):
            n += 1
    return n


# ---- decisions --------------------
def score_decisions(spec: BenchmarkSpec, state: RunState) -> tuple[list[str], list[str], list[str]]:
    """(excluded, missed must-exclude columns, wrongly excluded columns)."""
    excluded = state.excluded_columns()
    must = {c for p in spec.planted if p.expected_exclusion == "must" for c in p.columns}
    allowed = {c for p in spec.planted if p.expected_exclusion == "allowed" for c in p.columns}
    missed = sorted(must - set(excluded))
    wrong = sorted(set(excluded) - must - allowed)
    return sorted(excluded), missed, wrong


# ---- checklists / grounding --------------------
def _checks(doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    return list((doc or {}).get("checks") or [])


def score_grounding_and_method(ev: RunEvidence, sc: RunScore) -> None:
    vn = ev.last("verify_numbers", "critic")
    if vn is not None:
        by_id = {c["id"]: c["passed"] for c in _checks(vn)}
        sc.verify_pass = bool(by_id) and all(by_id.get(k, False) for k in ("refs_resolve", "no_bare_numbers"))
    rendered = any(r.tool == "render_report" and r.ok for r in ev.state.tool_calls)
    sc.report_ok = rendered if ev.report_exists is None else (rendered and ev.report_exists)
    sc.signed_off = bool(ev.state.critic_signoff)
    sc.reopens = len(ev.state.reopens)
    checks = [
        c
        for t in ("verify_numbers", "leakage_checklist", "methodology_checklist")
        for c in _checks(ev.last(t, "critic"))
    ]
    sc.critic_checks_total = len(checks)
    sc.critic_checks_passed = sum(1 for c in checks if c.get("passed"))


# ---- tool reliability / efficiency --------------------
def score_reliability(ev: RunEvidence, sc: RunScore) -> None:
    tools = [e for e in ev.trace if e.get("type") == "tool"]
    sc.tool_events = len(tools)
    sc.tool_errors = sum(1 for e in tools if not e.get("ok", True))
    sc.allowlist_rejections = sum(1 for e in tools if e.get("rejected") == "not_allowed")
    sc.tool_error_rate = (sc.tool_errors / sc.tool_events) if sc.tool_events else None
    llm_events = [e for e in ev.trace if e.get("type") == "llm_event"]
    sc.retries = sum(1 for e in llm_events if e.get("event") == "retry")
    # a fallback event with no ``to`` means "this profile failed and there was nothing to fall back to"
    # (the eval default): that is an LLM failure, not a fallback
    sc.fallbacks = sum(1 for e in llm_events if e.get("event") == "fallback" and e.get("to"))
    sc.rate_limit_wait_s = round(
        sum(float(e.get("seconds", 0) or 0) for e in llm_events if e.get("event") == "rate_limit_wait"), 1
    )
    sc.llm_failures = sum(1 for e in ev.trace if e.get("type") == "llm" and e.get("ok") is False)
    sc.failed_attempts = sum(1 for w in ev.state.warnings if w.code == "STEP_ATTEMPT_FAILED")


def score_efficiency(ev: RunEvidence, sc: RunScore) -> None:
    u = ev.state.llm_usage or {}
    sc.tokens = int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))
    sc.cost_usd = float(u.get("cost_usd", 0.0))
    sc.requests = int(u.get("requests", 0))
    per: dict[str, AgentUse] = {}
    for role, b in (u.get("by_role") or {}).items():
        per[role] = AgentUse(
            tokens=int(b.get("tokens", 0)),
            cost_usd=float(b.get("cost_usd", 0.0)),
            requests=int(b.get("requests", 0)),
        )
    for e in ev.trace:  # wall-clock per agent: the sum of its turns
        if e.get("type") == "turn" and e.get("agent"):
            per.setdefault(e["agent"], AgentUse()).seconds += float(e.get("seconds", 0) or 0)
    sc.per_agent = {k: v.model_copy(update={"seconds": round(v.seconds, 2)}) for k, v in per.items()}
    if ev.seconds is not None:
        sc.seconds = round(ev.seconds, 1)
    else:
        nodes = sum(float(e.get("seconds", 0) or 0) for e in ev.trace if e.get("type") == "node")
        sc.seconds = round(nodes, 1)


def score_model_quality(ev: RunEvidence, sc: RunScore) -> None:
    fe = ev.last("final_holdout_evaluation")
    sel = next((e for e in ev.state.experiments if e.selected), None)
    sc.selected_family = sel.model_family if sel else None
    if fe is None:
        return
    sc.metric, sc.higher_is_better = fe.get("metric"), fe.get("higher_is_better")
    sc.cv_mean, sc.cv_std, sc.test_score = fe.get("cv_mean"), fe.get("cv_std"), fe.get("test_score")
    sc.within_noise = fe.get("within_cv_noise")
    n = ev.naive
    if n is not None and n.metric == sc.metric and sc.higher_is_better is not None:
        sgn = 1.0 if sc.higher_is_better else -1.0
        sc.naive_cv, sc.naive_test = n.cv_mean, n.test_score
        if sc.test_score is not None:
            sc.test_vs_naive = sgn * (sc.test_score - n.test_score)
        if sc.cv_mean is not None:
            sc.cv_inflation = sgn * (n.cv_mean - sc.cv_mean)


# ---- one run --------------------
def score_run(
    spec: BenchmarkSpec,
    ev: RunEvidence,
    *,
    key: str = "",
    profile: str = "",
    repeat: int = 0,
    status: str | None = None,
    error: str | None = None,
) -> RunScore:
    s = ev.state
    sc = RunScore(
        key=key,
        profile=profile,
        dataset=spec.name,
        repeat=repeat,
        clean_control=spec.clean_control,
        stop_reason=s.stop_reason,
        error=error,
    )
    sc.leaky = any(p.expected_exclusion == "must" for p in spec.planted)
    fe_done = bool(s.dataset.split and s.dataset.split.final_eval_done)
    score_grounding_and_method(ev, sc)
    sc.completed = fe_done and sc.report_ok
    sc.status = status or ("completed" if sc.completed else "incomplete")
    sc.detection = score_detection(spec, ev)
    if sc.detection:
        sc.detection_recall = sum(d.detected for d in sc.detection) / len(sc.detection)
    sc.false_critical = count_false_critical(spec, ev)
    if spec.clean_control:
        sc.critical_on_clean = sc.false_critical
    sc.excluded, sc.missed_exclusions, sc.wrong_exclusions = score_decisions(spec, s)
    reviewed = bool(s.reviewed_steps)  # the Principal reached the decisions step
    if reviewed:
        sc.decision_ok = not sc.missed_exclusions and not sc.wrong_exclusions
    must = {c for p in spec.planted if p.expected_exclusion == "must" for c in p.columns}
    if must and reviewed:
        sc.leaks_excluded_rate = len(must & set(sc.excluded)) / len(must)
    score_reliability(ev, sc)
    score_efficiency(ev, sc)
    score_model_quality(ev, sc)
    return sc


# ---- aggregation --------------------
def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def _rate(xs: list[bool | None]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(bool(x) for x in xs) / len(xs), 4) if xs else None


def consistency(scores: list[RunScore]) -> dict[str, Any]:
    """Across repeats of the same (profile, dataset): the same columns excluded, the same model family."""
    groups: dict[tuple[str, str], list[RunScore]] = defaultdict(list)
    for s in scores:
        if s.completed:
            groups[(s.profile, s.dataset)].append(s)
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    if not groups:
        return {"groups": 0, "same_exclusions": None, "same_family": None, "exclusion_jaccard": None}
    same_ex, same_fam, jac = [], [], []
    for runs in groups.values():
        sets = [set(r.excluded) for r in runs]
        same_ex.append(all(x == sets[0] for x in sets))
        same_fam.append(len({r.selected_family for r in runs}) == 1)
        pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
        jac.append(statistics.fmean((len(a & b) / len(a | b)) if (a | b) else 1.0 for a, b in pairs))
    return {
        "groups": len(groups),
        "same_exclusions": _rate(same_ex),
        "same_family": _rate(same_fam),
        "exclusion_jaccard": _mean(jac),
    }


def aggregate(scores: list[RunScore]) -> dict[str, Any]:
    """Headline numbers for a set of runs (normally all runs of one profile)."""
    n = len(scores)
    done = [s for s in scores if s.completed]
    det = [d for s in scores for d in s.detection]
    clean = [s for s in scores if s.clean_control]
    per_agent: dict[str, dict[str, float]] = defaultdict(
        lambda: {"tokens": 0, "cost_usd": 0.0, "seconds": 0.0, "requests": 0}
    )
    for s in scores:
        for a, u in s.per_agent.items():
            for k in ("tokens", "cost_usd", "seconds", "requests"):
                per_agent[a][k] += getattr(u, k)
    tool_events = sum(s.tool_events for s in scores)
    return {
        "n_runs": n,
        "n_completed": len(done),
        "completion_rate": _rate([s.completed for s in scores]),
        "status_counts": dict(Counter(s.status for s in scores)),
        "detection_recall": round(sum(d.detected for d in det) / len(det), 4) if det else None,
        "problems_detected": sum(d.detected for d in det),
        "problems_planted": len(det),
        "critical_false_alarms_on_clean": sum(s.critical_on_clean or 0 for s in clean) if clean else None,
        "false_critical_all": sum(s.false_critical for s in scores),
        "wrong_exclusions": sum(len(s.wrong_exclusions) for s in scores),
        "missed_leak_exclusions": sum(len(s.missed_exclusions) for s in scores),
        "decision_accuracy": _rate([s.decision_ok for s in scores]),
        "leaks_excluded_rate": _mean([s.leaks_excluded_rate for s in scores]),
        "verify_pass_rate": _rate([s.verify_pass for s in scores]),
        "report_render_rate": _rate([s.report_ok for s in scores]),
        "signoff_rate": _rate([s.signed_off for s in scores]),
        "within_noise_rate": _rate([s.within_noise for s in done]),
        "tool_error_rate": round(sum(s.tool_errors for s in scores) / tool_events, 4)
        if tool_events
        else None,
        "allowlist_rejections": sum(s.allowlist_rejections for s in scores),
        "retries": sum(s.retries for s in scores),
        "fallbacks": sum(s.fallbacks for s in scores),
        "llm_failures": sum(s.llm_failures for s in scores),
        "failed_attempts": sum(s.failed_attempts for s in scores),
        "mean_test_vs_naive_clean": _mean(
            [s.test_vs_naive for s in done if s.naive_test is not None and not _is_leaky(s)]
        ),
        "mean_cv_inflation_leaky": _mean([s.cv_inflation for s in done if _is_leaky(s)]),
        "tokens_total": sum(s.tokens for s in scores),
        "tokens_per_run": _mean([float(s.tokens) for s in scores]),
        "cost_usd_total": round(sum(s.cost_usd for s in scores), 4),
        "cost_usd_per_run": _mean([s.cost_usd for s in scores]),
        "seconds_per_run": _mean([s.seconds for s in scores]),
        "per_agent": {a: {k: round(v, 4) for k, v in u.items()} for a, u in per_agent.items()},
        "consistency": consistency(scores),
    }


def _is_leaky(s: RunScore) -> bool:
    return s.leaky
