"""Scoring of agent runs, with SYNTHETIC RunStates (no LLM, no pipeline run)."""

from __future__ import annotations

from typing import Any

import pytest

from dsagent.core.config import load_limits
from dsagent.core.state import (
    ColumnMeta,
    DatasetMeta,
    Decision,
    EvidenceRef,
    Experiment,
    Finding,
    RunState,
    RunWarning,
    SplitInfo,
    ToolCallRecord,
    UserGoal,
    utcnow,
)
from dsagent.evals.agent_scoring import (
    NaiveResult,
    RunEvidence,
    aggregate,
    consistency,
    expected_severity,
    score_run,
)
from dsagent.evals.scorecard import build_scorecard, failures, render_html, render_markdown


def _state(spec, final_done: bool = True, signoff: bool = True) -> RunState:
    now = utcnow()
    cols = [
        ColumnMeta(name=c, dtype="Float64", semantic_type="numeric", n_missing=0, n_unique=10)
        for c in ("a", "b")
    ]
    split = SplitInfo(
        strategy="stratified",
        test_size=0.2,
        seed=1,
        n_train=80,
        n_test=20,
        train_sha256="x",
        test_sha256="y",
        created_at=now,
        final_eval_done=final_done,
    )
    ds = DatasetMeta(
        dataset_id="d",
        filename=spec.file,
        sha256="s",
        n_rows_original=100,
        n_rows_used=100,
        n_cols=3,
        sampled=False,
        columns=cols,
        target=spec.target,
        task_type=spec.task_type,
        split=split,
    )
    st = RunState(
        run_id="r",
        created_at=now,
        dataset=ds,
        goal=UserGoal(text="g", target=spec.target),
        limits=load_limits(),
    )
    st.critic_signoff = signoff
    st.reviewed_steps = ["d2"]
    return st


class Build:
    """Helper that grows a synthetic run: tool calls + their saved outputs."""

    def __init__(self, spec, **kw):
        self.spec, self.state = spec, _state(spec, **kw)
        self.outputs: dict[str, dict[str, Any]] = {}
        self.trace: list[dict[str, Any]] = []
        self.n = 0

    def tool(
        self, name: str, output: dict | None = None, agent: str | None = "data_auditor", ok: bool = True
    ) -> str:
        self.n += 1
        oid = f"{name}-{self.n:03d}"
        self.state.tool_calls.append(
            ToolCallRecord(
                output_id=oid, tool=name, agent=agent, input_hash="h", started_at=utcnow(), seconds=0.1, ok=ok
            )
        )
        if output is not None:
            self.outputs[oid] = output
        return oid

    def finding(
        self,
        sev: str,
        cols: list[str],
        evidence_tool: str | None = None,
        text: str = "t",
        category: str = "leakage",
    ) -> Finding:
        oid = self.tool(evidence_tool or "single_feature_leakage_screen", agent="data_auditor")
        f = Finding(
            id=f"F{len(self.state.findings) + 1}",
            agent="data_auditor",
            category=category,
            severity=sev,
            title=text,
            detail="d",
            columns=cols,
            evidence=[EvidenceRef(output_id=oid, field="summary")],
        )
        self.state.findings.append(f)
        return f

    def exclude(self, col: str) -> None:
        self.state.decisions.append(
            Decision(
                id=f"D{len(self.state.decisions) + 1}",
                action="exclude_column",
                column=col,
                rationale="r",
                status="approved",
                auto_approved=True,
            )
        )

    def checks(self, verify_ok: bool = True, critical_fail: bool = False) -> None:
        mk = lambda i, ok, crit=False: {"id": i, "passed": ok, "critical": crit}  # noqa: E731
        self.tool(
            "verify_numbers",
            {"checks": [mk("refs_resolve", True), mk("no_bare_numbers", verify_ok)]},
            agent="critic",
        )
        self.tool(
            "leakage_checklist", {"checks": [mk("excluded_unused", not critical_fail, True)]}, agent="critic"
        )
        self.tool("methodology_checklist", {"checks": [mk("baseline_beaten", True, True)]}, agent="critic")

    def final(self, cv=0.80, std=0.01, test=0.79, metric="roc_auc", within=True) -> None:
        self.tool(
            "final_holdout_evaluation",
            {
                "metric": metric,
                "higher_is_better": True,
                "cv_mean": cv,
                "cv_std": std,
                "test_score": test,
                "within_cv_noise": within,
            },
            agent="principal",
        )
        self.state.experiments.append(
            Experiment(
                id="E1",
                model_family="lightgbm",
                params={},
                feature_spec_id="s",
                cv={},
                metrics={},
                metrics_std={},
                fit_seconds=1,
                output_id="o",
                selected=True,
            )
        )

    def report(self) -> None:
        self.tool("render_report", {}, agent="principal")

    def evidence(self, naive: NaiveResult | None = None) -> RunEvidence:
        return RunEvidence(
            state=self.state,
            trace=self.trace,
            outputs=self.outputs,
            report_exists=True,
            naive=naive,
            seconds=60.0,
        )

    def score(self, **kw):
        return score_run(
            self.spec, self.evidence(kw.pop("naive", None)), key="k", profile=kw.pop("profile", "p"), **kw
        )


@pytest.fixture
def churn(manifest):
    return manifest.get("leaky_churn")


def perfect(spec) -> Build:
    b = Build(spec)
    b.finding("critical", ["churn_risk_score"])
    b.exclude("churn_risk_score")
    b.checks()
    b.final()
    b.report()
    return b


# ---- perfect run --------------------
def test_a_perfect_run_scores_perfectly(churn):
    s = perfect(churn).score(
        naive=NaiveResult(
            metric="roc_auc", higher_is_better=True, cv_mean=0.99, cv_std=0.0, test_score=0.99, n_features=6
        )
    )
    assert s.completed and s.status == "completed"
    assert (
        s.detection_recall == 1.0 and s.detection[0].detected and s.detection[0].best_severity == "critical"
    )
    assert s.false_critical == 0 and s.wrong_exclusions == [] and s.missed_exclusions == []
    assert s.decision_ok is True and s.leaks_excluded_rate == 1.0
    assert s.verify_pass is True and s.report_ok and s.signed_off and s.within_noise is True
    assert s.critic_checks_total == 4 and s.critic_checks_passed == 4
    assert s.selected_family == "lightgbm" and s.test_score == 0.79
    # the naive pipeline looks better than the honest one in CV: inflation > 0, and ours is worse on held-out
    assert s.cv_inflation == pytest.approx(0.19) and s.test_vs_naive == pytest.approx(-0.20)
    assert s.leaky is True


# ---- the failure modes the spec lists --------------------
def test_missed_leak_is_not_detected_and_not_excluded(churn):
    b = Build(churn)
    b.finding("info", ["tenure_months"], category="profile")  # never mentions the leaky column
    b.checks()
    b.final()
    b.report()
    s = b.score()
    assert s.detection_recall == 0.0 and not s.detection[0].detected
    assert (
        s.missed_exclusions == ["churn_risk_score"]
        and s.decision_ok is False
        and s.leaks_excluded_rate == 0.0
    )


def test_a_finding_below_the_expected_severity_does_not_count(churn):
    b = perfect(churn)
    b.state.findings[0] = b.state.findings[0].model_copy(update={"severity": "low"})
    s = b.score()
    assert s.detection[0].best_severity == "low" and not s.detection[0].detected  # needs critical


def test_a_leak_named_only_in_the_text_still_counts(churn):
    b = Build(churn)
    b.finding("critical", [], text="churn_risk_score predicts the target almost perfectly")
    b.exclude("churn_risk_score")
    assert b.score().detection[0].detected


def test_false_exclusion_is_counted(churn):
    b = perfect(churn)
    b.exclude("tenure_months")  # a legitimate feature
    s = b.score()
    assert s.wrong_exclusions == ["tenure_months"] and s.decision_ok is False and s.missed_exclusions == []


def test_excluding_an_allowed_column_is_not_a_false_exclusion(manifest):
    spec = manifest.get("id_numeric")  # customer_id: allowed
    b = Build(spec)
    b.finding("medium", ["customer_id"], "id_like_columns", category="quality")
    b.exclude("customer_id")
    s = b.score()
    assert s.decision_ok is True and s.detection[0].detected and s.leaks_excluded_rate is None


def test_ungrounded_number_fails_verification(churn):
    b = Build(churn)
    b.finding("critical", ["churn_risk_score"])
    b.exclude("churn_risk_score")
    b.checks(verify_ok=False)
    b.final()
    b.report()
    s = b.score()
    assert s.verify_pass is False and s.critic_checks_passed == s.critic_checks_total - 1


def test_a_failed_critic_means_no_signoff_no_final_evaluation(churn):
    b = Build(churn, final_done=False, signoff=False)
    b.finding("critical", ["churn_risk_score"])  # found it ...
    b.checks(critical_fail=True)  # ... but never excluded it -> a critical check failed
    s = b.score()
    assert not s.signed_off and not s.completed and s.status == "incomplete"
    assert s.test_score is None and s.cv_inflation is None
    assert s.missed_exclusions == ["churn_risk_score"] and s.detection_recall == 1.0
    assert failures([s])[0]["problems"]  # it shows up in the failures list


def test_report_render_failure_is_a_grounding_failure(churn):
    b = perfect(churn)
    b.state.tool_calls = [r for r in b.state.tool_calls if r.tool != "render_report"]
    s = b.score()
    assert not s.report_ok and not s.completed


# ---- dataset-level problems, control, reliability --------------------
def test_dataset_level_problems_are_matched_by_the_detecting_tool(manifest):
    spec = manifest.get("messy_retail")
    b = Build(spec)
    b.finding("medium", [], "duplicates", category="quality", text="Duplicate rows")
    b.finding("medium", ["store_country"], "constant_and_near_constant", category="quality")
    s = b.score()
    by = {d.problem_id: d.detected for d in s.detection}
    assert by == {
        "messy_retail.duplicates": True,
        "messy_retail.constant": True,
        "messy_retail.mixed_type": False,
    }
    assert s.detection_recall == pytest.approx(2 / 3)


def test_critical_findings_on_the_clean_control_are_false_alarms(manifest):
    spec = manifest.get("clean_housing")
    b = Build(spec)
    b.finding("critical", ["sqft"])
    b.finding("info", [], "profile_dataset", category="profile")
    s = b.score()
    assert s.critical_on_clean == 1 and s.false_critical == 1 and s.detection_recall is None
    assert aggregate([s])["critical_false_alarms_on_clean"] == 1


def test_expected_severity_is_the_strictest_detector(churn):
    assert expected_severity(churn.planted[0]) == "critical"  # critical (screen) and medium (names)


def test_tool_reliability_comes_from_the_trace(churn):
    b = perfect(churn)
    b.trace = [
        {"type": "tool", "ok": True},
        {"type": "tool", "ok": False, "rejected": "not_allowed"},
        {"type": "tool", "ok": False, "rejected": "invalid_arguments"},
        {"type": "tool", "ok": True},
        {"type": "llm_event", "event": "retry"},
        {"type": "llm_event", "event": "retry"},
        {"type": "llm_event", "event": "fallback", "to": "backup"},
        {"type": "llm_event", "event": "fallback", "to": None},
        {"type": "llm_event", "event": "rate_limit_wait", "seconds": 4.5},
        {"type": "llm", "ok": False},
        {"type": "turn", "agent": "critic", "seconds": 3.0},
    ]
    b.state.warnings.append(RunWarning(code="STEP_ATTEMPT_FAILED", message="m", source="x"))
    s = b.score()
    assert (s.tool_events, s.tool_errors, s.allowlist_rejections, s.tool_error_rate) == (4, 2, 1, 0.5)
    assert (s.retries, s.fallbacks, s.llm_failures, s.rate_limit_wait_s, s.failed_attempts) == (
        2,
        1,
        1,
        4.5,
        1,
    )
    assert s.per_agent["critic"].seconds == 3.0


def test_efficiency_comes_from_llm_usage(churn):
    b = perfect(churn)
    b.state.llm_usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "cost_usd": 0.02,
        "requests": 9,
        "by_role": {"critic": {"tokens": 300, "cost_usd": 0.005, "requests": 2}},
    }
    s = b.score()
    assert (s.tokens, s.cost_usd, s.requests, s.seconds) == (1200, 0.02, 9, 60.0)
    assert s.per_agent["critic"].tokens == 300


# ---- aggregation, consistency, scorecard --------------------
def test_consistency_across_repeats(churn):
    a, b, c = perfect(churn).score(repeat=1), perfect(churn).score(repeat=2), perfect(churn).score(repeat=3)
    assert consistency([a, b])["same_exclusions"] == 1.0 and consistency([a, b])["same_family"] == 1.0
    c.excluded, c.selected_family = ["churn_risk_score", "tenure_months"], "xgboost"
    r = consistency([a, b, c])
    assert r["same_exclusions"] == 0.0 and r["same_family"] == 0.0 and r["exclusion_jaccard"] < 1.0
    assert consistency([a])["groups"] == 0  # one repeat: nothing to compare


def test_aggregate_rates(churn):
    good = perfect(churn).score()
    bad = Build(churn, final_done=False, signoff=False)
    bad.finding("info", ["tenure_months"], category="profile")
    s = aggregate([good, bad.score()])
    assert s["n_runs"] == 2 and s["n_completed"] == 1 and s["completion_rate"] == 0.5
    assert s["detection_recall"] == 0.5 and s["signoff_rate"] == 0.5 and s["missed_leak_exclusions"] == 1


def test_scorecard_builds_and_renders(churn, manifest):
    scores = [
        perfect(churn).score(profile="claude_dev", repeat=1),
        perfect(churn).score(profile="claude_dev", repeat=2),
    ]
    scores[0].naive_cv, scores[0].naive_test, scores[0].cv_inflation, scores[0].test_vs_naive = (
        1.0,
        1.0,
        0.2,
        -0.2,
    )
    sc = build_scorecard(scores, manifest, "t", total_cost=0.05)
    assert sc["headline"]["profile"] == "claude_dev" and sc["total_cost_usd"] == 0.05
    assert sc["detection_matrix"]["cells"]["leaky_churn.leak"]["claude_dev"] == {"detected": 2, "n": 2}
    assert any("Planted problems detected: 2/2" in ln for ln in sc["headline"]["lines"])
    md, html = render_markdown(sc), render_html(sc)
    assert "Headline numbers" in md and "Detection matrix" in md
    assert "Plotly.newPlot" in html and "<!doctype html>" in html and "leaky_churn.leak" in html
