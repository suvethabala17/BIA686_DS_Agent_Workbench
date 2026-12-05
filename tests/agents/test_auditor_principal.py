"""Data Auditor and Principal turns with a scripted LLM: evidence is checked, decisions need evidence."""

from __future__ import annotations

import pytest

from dsagent.agents.auditor import AUDITOR_SPEC, AUDITOR_TOOLS, PROFILE_TOOLS, QUALITY_TOOLS, run_audit_step
from dsagent.agents.principal import PRINCIPAL_SPEC, plan_run, review_findings
from dsagent.core.outputs import TOOL_REGISTRY
from dsagent.core.plan import validate_plan
from dsagent.core.refs import resolve_refs
from dsagent.core.state import EvidenceRef, Finding, Plan, PlanStep, StepKind
from dsagent.tools.playbooks import PLAYBOOK_TOOLS
from tests.agents.conftest import Script, last_tool_json, offered_tools, reply, tool_messages


def audit_state(state, kind=StepKind.profile):
    state.plan = validate_plan(Plan(steps=[PlanStep(id="x", kind=kind, agent="data_auditor")]))
    return next(s for s in state.plan.steps if s.kind == kind)


def finding(detail="Missing share is {{ref:profile_dataset-001.pct_missing_cells}}.", **kw):
    f = {
        "category": "profile",
        "severity": "info",
        "title": "Missing data overview",
        "detail": detail,
        "columns": ["x"],
        "evidence": [{"output_id": "profile_dataset-001", "field": "pct_missing_cells"}],
    }
    return {**f, **kw}


# ---- allowlists -------------------------------------------------------------------------------------------
def test_auditor_allowlist_is_exactly_profiling_quality_and_their_charts():
    assert set(AUDITOR_SPEC.allowed_tools) == set(AUDITOR_TOOLS) | set(PLAYBOOK_TOOLS)
    assert set(AUDITOR_TOOLS) == set(PROFILE_TOOLS) | set(QUALITY_TOOLS)
    assert all(t in TOOL_REGISTRY for t in AUDITOR_TOOLS)
    for forbidden in ("train_cv", "final_holdout_evaluation", "shap_global", "optuna_search", "drop_columns"):
        assert forbidden not in AUDITOR_TOOLS
    for t in ("single_feature_leakage_screen", "temporal_leakage_check", "target_proxy_names", "histogram"):
        assert t in AUDITOR_TOOLS


def test_principal_allowlist_has_planning_tools_plus_the_two_it_runs_itself():
    assert set(PRINCIPAL_SPEC.allowed_tools) == {
        "suggest_targets",
        "detect_task_type",
        "list_metrics_for_task",
        "final_holdout_evaluation",  # once, after the Critic's sign-off (called by the graph)
        "render_report",  # fills the report template
        "export_pipeline_code",  # writes pipeline.py after the final evaluation
        "save_final_model",  # saves the refit pipeline + model card after the final evaluation (Phase 6)
        *PLAYBOOK_TOOLS,  # read-only
    }
    assert all(t in TOOL_REGISTRY for t in PRINCIPAL_SPEC.allowed_tools)


def test_each_audit_step_only_offers_its_own_tools(make_runtime):
    script = Script(
        reply(("submit_audit", {"findings": [finding(evidence=[{"output_id": "a-1", "field": "x"}])]}))
    )
    runtime, ctx, state, _ = make_runtime(script)
    step = audit_state(state, StepKind.quality)
    run_audit_step(runtime, state, step, ctx)
    offered = offered_tools(script.requests[0])
    assert set(offered) == set(QUALITY_TOOLS) | set(PLAYBOOK_TOOLS) | {"submit_audit"}  # not the profiling tools


# ---- the auditor's findings are checked ------------------------------------------------------------------
def test_findings_are_recorded_with_real_evidence_and_resolvable_numbers(make_runtime):
    def submit(kw):
        oid = last_tool_json(kw)["output_id"]
        return reply(
            (
                "submit_audit",
                {
                    "findings": [
                        finding(
                            detail=f"Missing cells: {{{{ref:{oid}.pct_missing_cells}}}} of the table.",
                            evidence=[{"output_id": oid, "field": "pct_missing_cells"}],
                        )
                    ]
                },
            )
        )

    script = Script(reply(("profile_dataset", {})), submit)
    runtime, ctx, state, _ = make_runtime(script)
    step = audit_state(state)
    res = run_audit_step(runtime, state, step, ctx)
    assert res.ok and script.exhausted
    (f,) = state.findings
    assert (f.id, f.agent, f.columns) == ("F1", "data_auditor", ["x"])
    assert f.evidence == [EvidenceRef(output_id="profile_dataset-001", field="pct_missing_cells")]
    assert (
        resolve_refs(f.detail, ctx.paths, state) == "Missing cells: 0 of the table."
    )  # the number comes from the tool


def test_a_fake_ref_or_a_bare_number_is_rejected_and_the_llm_corrects_it(make_runtime):
    good = finding()
    script = Script(
        reply(("profile_dataset", {})),
        reply(
            ("submit_audit", {"findings": [finding(detail="Missing is {{ref:profile_dataset-099.n_rows}}.")]})
        ),
        reply(("submit_audit", {"findings": [finding(detail="About 12 percent is missing.")]})),
        reply(
            (
                "submit_audit",
                {"findings": [finding(evidence=[{"output_id": "profile_dataset-001", "field": "nope"}])]},
            )
        ),
        reply(("submit_audit", {"findings": [finding(columns=["not_a_column"])]})),
        reply(("submit_audit", {"findings": [good]})),
    )
    runtime, ctx, state, _ = make_runtime(script)
    state.limits = state.limits.model_copy(
        update={"agents": state.limits.agents.model_copy(update={"max_errors_per_turn": 9})}
    )
    res = run_audit_step(runtime, state, audit_state(state), ctx)
    assert res.ok and res.n_errors == 4 and len(state.findings) == 1
    msgs = [m for m in tool_messages(script.requests[-1]) if m.startswith("ERROR")]
    assert "no tool output 'profile_dataset-099'" in msgs[0]
    assert "bare number" in msgs[1] and "12" in msgs[1]
    assert "no field 'nope'" in msgs[2]
    assert "unknown column" in msgs[3]


def test_rejected_findings_are_never_stored(make_runtime):
    bad = reply(("submit_audit", {"findings": [finding(detail="Fake {{ref:duplicates-077.n_rows}}")]}))
    script = Script(*[bad] * 5)
    runtime, ctx, state, _ = make_runtime(script)
    res = run_audit_step(runtime, state, audit_state(state), ctx)
    assert not res.ok and state.findings == []


# ---- principal: decisions ------------------------------------------------------------------------------
def leak_state(state, ctx):
    """A run with one critical leakage finding backed by a real tool output."""
    from dsagent.tools import quality as Q

    out = Q.target_proxy_names(ctx, Q.ProxyNamesInput())  # real output id, real fields
    state.findings.append(
        Finding(
            id="F1",
            agent="data_auditor",
            category="leakage",
            severity="critical",
            title="x predicts y alone",
            detail=f"Flagged. {{{{ref:{out.output_id}.summary}}}}",
            columns=["x"],
            evidence=[EvidenceRef(output_id=out.output_id, field="summary")],
        )
    )
    return out.output_id


def decision(oid, **kw):
    d = {
        "action": "exclude_column",
        "column": "x",
        "rationale": "Critical leakage flag, see the screen.",
        "finding_ids": ["F1"],
        "evidence": [{"output_id": oid, "field": "summary"}],
    }
    return {**d, **kw}


def test_decisions_are_recorded_with_rationale_evidence_and_approval_status(make_runtime):
    script = Script()
    runtime, ctx, state, _ = make_runtime(script)
    oid = leak_state(state, ctx)
    script.queue.append(reply(("submit_review", {"decisions": [decision(oid)]})))
    res = review_findings(runtime, state, ctx)
    assert res.ok and script.requests[0]["tools"][0]["function"]["name"] == "submit_review"
    assert offered_tools(script.requests[0]) == ["submit_review"]  # the review needs no data tools
    (d,) = state.decisions
    assert (d.id, d.action, d.column, d.finding_ids) == ("D1", "exclude_column", "x", ["F1"])
    assert d.evidence == [EvidenceRef(output_id=oid, field="summary")]
    assert d.auto_approved is True and d.status == "approved"  # default: auto-approve
    assert state.excluded_columns() == ["x"]


def test_without_auto_approve_decisions_wait_for_approval(make_runtime):
    script = Script()
    runtime, ctx, state, _ = make_runtime(script)
    state.auto_approve = False
    oid = leak_state(state, ctx)
    script.queue.append(reply(("submit_review", {"decisions": [decision(oid)]})))
    assert review_findings(runtime, state, ctx).ok
    d = state.decisions[0]
    assert (d.auto_approved, d.status) == (False, "pending_approval")
    assert state.excluded_columns() == []  # nothing takes effect until approved


def test_exclusions_need_evidence_and_critical_findings_need_a_decision(make_runtime):
    script = Script()
    runtime, ctx, state, _ = make_runtime(script)
    oid = leak_state(state, ctx)
    script.queue += [
        reply(("submit_review", {"decisions": []})),  # critical finding unanswered
        reply(("submit_review", {"decisions": [decision(oid, evidence=[])]})),  # no evidence
        reply(
            ("submit_review", {"decisions": [decision(oid, evidence=[{"output_id": "x-9", "field": "a"}])]})
        ),
        reply(("submit_review", {"decisions": [decision(oid, column="y")]})),  # the target
        reply(("submit_review", {"decisions": [decision(oid, rationale="AUC is 0.99.")]})),  # bare number
        reply(("submit_review", {"decisions": [decision(oid, finding_ids=["F9"])]})),
        reply(("submit_review", {"decisions": [decision(oid)]})),
    ]
    state.limits = state.limits.model_copy(
        update={"agents": state.limits.agents.model_copy(update={"max_errors_per_turn": 9})}
    )
    res = review_findings(runtime, state, ctx)
    assert res.ok and res.n_errors == 6 and len(state.decisions) == 1
    msgs = [m for m in tool_messages(script.requests[-1]) if m.startswith("ERROR")]
    assert "critical finding F1" in msgs[0]
    assert "needs at least one evidence" in msgs[1]
    assert "no tool output 'x-9'" in msgs[2]
    assert "target column" in msgs[3]
    assert "bare number" in msgs[4]
    assert "unknown finding id" in msgs[5]


def test_an_exclusion_whose_evidence_is_invented_is_never_recorded(make_runtime):
    script = Script()
    runtime, ctx, state, _ = make_runtime(script)
    leak_state(state, ctx)
    bad = reply(("submit_review", {"decisions": [decision("single_feature_leakage_screen-042")]}))
    script.queue += [bad] * 5
    res = review_findings(runtime, state, ctx)
    assert not res.ok and state.decisions == [] and state.excluded_columns() == []


# ---- principal: plan ---------------------------------------------------------------------------------------
def test_principal_plan_uses_tools_then_submits_and_question_when_ambiguous(make_runtime, small_csv):
    import polars as pl

    df = pl.read_csv(small_csv)
    script = Script(
        reply(("suggest_targets", {"goal_text": "predict something"})),
        reply(("list_metrics_for_task", {"task_type": "binary"})),
        reply(
            (
                "submit_plan",
                {
                    "target": None,
                    "steps": [{"kind": "profile"}],
                    "questions": ["Which column is the outcome?"],
                },
            )
        ),
    )
    runtime, ctx, state, _ = make_runtime(script)
    res, draft = plan_run(runtime, state, ctx, df, "4 cols")
    assert res.ok and draft.target is None and draft.questions == ["Which column is the outcome?"]
    assert [r.tool for r in state.tool_calls] == ["suggest_targets", "list_metrics_for_task"]
    assert all(r.agent == "principal" for r in state.tool_calls)
    assert set(offered_tools(script.requests[0])) == {
        "suggest_targets",
        "detect_task_type",
        "list_metrics_for_task",
        "submit_plan",
        *PLAYBOOK_TOOLS,
    }


@pytest.mark.parametrize(
    ("draft", "why"),
    [
        (
            {"target": None, "steps": [{"kind": "profile"}]},
            "no target was chosen",
        ),  # neither a target nor a question
        ({"target": "ghost", "steps": [{"kind": "profile"}]}, "not a column"),
        ({"target": "y", "metric": "rmse", "steps": [{"kind": "profile"}]}, "not valid for a binary"),
        ({"target": "y", "steps": []}, "steps"),
    ],
)
def test_principal_plan_rejects_illegal_drafts_and_can_correct(make_runtime, small_csv, draft, why):
    import polars as pl

    df = pl.read_csv(small_csv)
    ok = {"target": "y", "metric": "roc_auc", "steps": [{"kind": "modeling"}]}
    script = Script(reply(("submit_plan", draft)), reply(("submit_plan", ok)))
    runtime, ctx, state, _ = make_runtime(script)
    state.goal.target = None
    res, parsed = plan_run(runtime, state, ctx, df, "s")
    assert res.ok and res.n_errors == 1 and parsed.target == "y"
    assert why in tool_messages(script.requests[-1])[0]
