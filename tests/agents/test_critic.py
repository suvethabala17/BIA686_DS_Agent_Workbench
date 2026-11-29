"""The Critic's deterministic tools catch PLANTED mistakes, on a real (small) run with real tools; no LLM.

Each planted mistake must fail the relevant checklist with a CRITICAL check, which is what blocks the final
evaluation. The honest run passes everything, so the failures are caused by the planted mistake alone.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dsagent.agents.common import call_tool
from dsagent.agents.critic import CRITIC_SPEC, CriticVerdict, failed_critical, make_validator
from dsagent.agents.model_builder import MODEL_SPEC, finalize_models
from dsagent.core.context import ToolContext
from dsagent.core.plan import validate_plan
from dsagent.core.refs import RefResolver
from dsagent.core.run import create_run
from dsagent.core.splitting import HeldOutAccessError, load_test_for_final_eval, step_scope
from dsagent.core.state import Decision, EvidenceRef, Finding, Plan, PlanStep, StepKind
from dsagent.tools.critique import (
    LeakageChecklistInput,
    MethodologyChecklistInput,
    VerifyNumbersInput,
    leakage_checklist,
    methodology_checklist,
    verify_numbers,
)
from dsagent.tools.features import FeatureSpec, InteractionOp, RatioOp, with_exclusions


def build(state, root, *, spec: FeatureSpec | None = None, trials: int = 0):
    """A modeled run: baseline + lightgbm CV, leaderboard, overfit gap, experiments recorded."""
    ctx = ToolContext.from_run(state, root, agent="model_builder")
    spec = spec or FeatureSpec()
    state.feature_spec = spec.model_dump(mode="json")
    sd = spec.model_dump(mode="json")
    call_tool(ctx, MODEL_SPEC, "baseline", spec=sd)
    call_tool(ctx, MODEL_SPEC, "train_cv", family="lightgbm", spec=sd)
    if trials:
        call_tool(ctx, MODEL_SPEC, "optuna_search", family="lightgbm", spec=sd, n_trials=trials)
    lb = call_tool(ctx, MODEL_SPEC, "leaderboard")
    call_tool(ctx, MODEL_SPEC, "overfit_gap", cv_ref=lb.selected_ref)
    finalize_models(state, ctx)
    ctx.agent = "critic"
    return ctx


@pytest.fixture
def run2(tmp_path, runs_root):
    """A run with two numeric features (x1, x2) and a categorical one, for specs that combine columns."""
    rng = np.random.default_rng(1)
    n = 500
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = ((x1 + 0.5 * x2 + rng.normal(size=n)) > 0).astype(int)
    df = pl.DataFrame(
        {"x1": x1.round(4), "x2": x2.round(4), "cat": rng.choice(["a", "b", "c"], n).tolist(), "y": y}
    )
    csv = tmp_path / "two.csv"
    df.write_csv(csv)
    return create_run(csv, goal="predict y", target="y", runs_root=runs_root, run_id="t-two")


def failed(out, *ids):
    """True when exactly the named checks failed, all of them critical (so the checklist did not pass)."""
    bad = {c.id: c for c in out.checks if not c.passed}
    return set(bad) == set(ids) and all(bad[i].critical for i in ids) and out.passed is False


@pytest.fixture
def honest(small_run, runs_root):
    ctx = build(small_run, runs_root)
    small_run.findings.append(
        Finding(
            id="F1",
            agent="model_builder",
            category="model",
            severity="info",
            title="Model comparison",
            detail="The selected model is {{ref:%s.selected_family}}."
            % next(r.output_id for r in small_run.tool_calls if r.tool == "leaderboard"),
            evidence=[
                EvidenceRef(
                    output_id=next(r.output_id for r in small_run.tool_calls if r.tool == "leaderboard"),
                    field="selected_family",
                )
            ],
        )
    )
    return small_run, ctx


# ---- the honest run passes everything --------------------------------------------------------------------
def test_an_honest_run_passes_every_checklist(honest):
    state, ctx = honest
    v = verify_numbers(ctx, VerifyNumbersInput())
    lk = leakage_checklist(ctx, LeakageChecklistInput())
    mc = methodology_checklist(ctx, MethodologyChecklistInput())
    for out in (v, lk, mc):
        assert out.passed and out.n_failed == 0, [c for c in out.checks if not c.passed]
    assert v.n_texts_checked == 2 and v.n_evidence_checked == 1
    assert {c.id for c in mc.checks} >= {"baseline_beaten", "overfit_reported", "selection_rule_followed"}
    assert "all" in lk.summary and "passed" in lk.summary


# ---- (a) a finding with a fake ref ----------------------------------------------------------------------------
def test_a_finding_with_a_fake_ref_fails_number_verification(honest):
    state, ctx = honest
    state.findings.append(
        Finding(
            id="F2",
            agent="model_builder",
            category="model",
            severity="info",
            title="Great score",
            detail="The AUC is {{ref:leaderboard-099.rows[0].mean}}.",  # no such output
            evidence=[EvidenceRef(output_id="leaderboard-099", field="rows[0].mean")],
        )
    )
    out = verify_numbers(ctx, VerifyNumbersInput())
    assert failed(out, "refs_resolve", "evidence_exists")
    assert any("leaderboard-099" in p for p in out.problems)
    assert "F2" in next(c for c in out.checks if c.id == "refs_resolve").detail or out.problems


def test_a_real_output_but_a_field_that_does_not_exist_also_fails(honest):
    state, ctx = honest
    lb = next(r.output_id for r in state.tool_calls if r.tool == "leaderboard")
    state.findings.append(
        Finding(
            id="F2",
            agent="model_builder",
            category="model",
            severity="info",
            title="x",
            detail="Value {{ref:%s.not_a_field}}." % lb,
            evidence=[EvidenceRef(output_id=lb, field="selected_family")],
        )
    )
    assert failed(verify_numbers(ctx, VerifyNumbersInput()), "refs_resolve")


def test_bare_numbers_in_llm_prose_fail_number_verification(honest):
    state, ctx = honest
    lb = next(r.output_id for r in state.tool_calls if r.tool == "leaderboard")
    state.findings.append(
        Finding(
            id="F2",
            agent="model_builder",
            category="model",
            severity="info",
            title="Accuracy is 93%",
            detail="It improved by 4 points.",
            evidence=[EvidenceRef(output_id=lb, field="selected_family")],
        )
    )
    state.decisions.append(
        Decision(id="D1", action="note", rationale="About 12 columns matter.", status="approved")
    )
    out = verify_numbers(ctx, VerifyNumbersInput())
    assert failed(out, "no_bare_numbers")
    assert "93%" in next(c for c in out.checks if c.id == "no_bare_numbers").detail


def test_column_and_feature_names_with_digits_are_not_bare_numbers(honest):
    state, ctx = honest
    lb = next(r.output_id for r in state.tool_calls if r.tool == "leaderboard")
    state.dataset.columns[0] = state.dataset.columns[0].model_copy(update={"name": "x"})
    state.findings.append(
        Finding(
            id="F2",
            agent="model_builder",
            category="model",
            severity="info",
            title="Feature num__age_2024 and 2024_sales matter",
            detail="Both appear in the model.",
            evidence=[EvidenceRef(output_id=lb, field="selected_family")],
        )
    )
    assert verify_numbers(ctx, VerifyNumbersInput()).passed


# ---- (b) an excluded leaky column sneaked into the FeatureSpec ---------------------------------------------
def exclude(state, column: str):
    state.decisions.append(
        Decision(id="D1", action="exclude_column", column=column, rationale="Leaky.", status="approved")
    )


def test_an_excluded_column_in_the_final_spec_fails_the_leakage_checklist(small_run, runs_root):
    exclude(small_run, "flag")
    ctx = build(small_run, runs_root, spec=FeatureSpec())  # the spec still reads `flag` (no drop applied)
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert failed(out, "excluded_not_in_spec")
    assert "flag" in next(c for c in out.checks if c.id == "excluded_not_in_spec").detail


def test_the_exclusion_is_caught_even_when_it_hides_inside_a_ratio_with_a_drop_step(run2, runs_root):
    exclude(run2, "x2")
    sneaky = with_exclusions(
        FeatureSpec(steps=[RatioOp(numerator="x1", denominator="x2", name="x1_over_x2")]), ["x2"]
    )
    ctx = build(run2, runs_root, spec=sneaky)  # `x2` is dropped as a column but still READ by the ratio
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert failed(out, "excluded_not_in_spec")
    assert "x2" in out.spec_reads


def test_a_spec_that_respects_the_exclusion_passes(small_run, runs_root):
    exclude(small_run, "flag")
    ctx = build(small_run, runs_root, spec=with_exclusions(FeatureSpec(), ["flag"]))
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert out.passed and "flag" not in out.spec_reads


def test_experiments_trained_on_another_spec_fail(honest):
    state, ctx = honest
    state.experiments[0] = state.experiments[0].model_copy(update={"feature_spec_id": "deadbeef00"})
    assert failed(leakage_checklist(ctx, LeakageChecklistInput()), "experiments_use_final_spec")


def test_a_critical_leakage_finding_that_was_not_excluded_fails(honest):
    state, ctx = honest
    state.findings.append(
        Finding(
            id="F2",
            agent="data_auditor",
            category="leakage",
            severity="critical",
            title="cat leaks",
            detail="x",
            columns=["cat"],
        )
    )
    assert failed(leakage_checklist(ctx, LeakageChecklistInput()), "critical_leakage_excluded")
    exclude(state, "cat")  # approved exclusion... but the spec still reads it
    assert failed(leakage_checklist(ctx, LeakageChecklistInput()), "excluded_not_in_spec")


def test_a_missing_feature_spec_fails(honest):
    state, ctx = honest
    state.feature_spec = None
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert out.passed is False
    # no spec to compare either, so the experiments cannot be tied to one
    assert failed(out, "excluded_not_in_spec", "experiments_use_final_spec")


# ---- (c) the held-out split read before the final evaluation ------------------------------------------------
def test_a_final_evaluation_before_the_critic_fails_the_leakage_checklist(honest):
    state, ctx = honest
    ctx.agent = "model_builder"  # a rogue agent evaluates on the test split early
    from dsagent.tools.modeling import FinalEvalInput, final_holdout_evaluation

    final_holdout_evaluation(ctx, FinalEvalInput(cv_ref=state.experiments[-1].ref or ""))
    ctx.agent = "critic"
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert failed(out, "test_split_untouched")
    detail = next(c for c in out.checks if c.id == "test_split_untouched").detail
    assert "final_holdout_evaluation call(s) already recorded" in detail and "flag" in detail
    # after the legitimate final evaluation the other stage expects exactly this
    assert leakage_checklist(ctx, LeakageChecklistInput(stage="after_final")).passed


def test_a_direct_read_of_the_test_split_without_any_tool_is_caught_by_the_flag(honest):
    state, ctx = honest
    with step_scope(StepKind.final_evaluation):  # in-process code can enter the scope: the checklist notices
        load_test_for_final_eval(state, ctx.paths.root)
    out = leakage_checklist(ctx, LeakageChecklistInput())
    assert failed(out, "test_split_untouched")
    assert "already set" in next(c for c in out.checks if c.id == "test_split_untouched").detail
    with pytest.raises(HeldOutAccessError):  # and the split itself refuses a second read
        with step_scope(StepKind.final_evaluation):
            load_test_for_final_eval(state, ctx.paths.root)


def test_a_modified_test_file_is_caught_by_its_hash(honest):
    state, ctx = honest
    ctx.paths.test_parquet.write_bytes(ctx.paths.test_parquet.read_bytes() + b"x")
    assert failed(leakage_checklist(ctx, LeakageChecklistInput()), "test_split_untouched")


def test_after_final_expects_exactly_one_read(honest):
    state, ctx = honest
    assert failed(leakage_checklist(ctx, LeakageChecklistInput(stage="after_final")), "test_split_read_once")


# ---- methodology --------------------------------------------------------------------------------------------
def test_a_baseline_that_is_not_beaten_fails(honest):
    state, ctx = honest
    sel = next(e for e in state.experiments if e.selected)
    dummy = next(e for e in state.experiments if e.model_family == "dummy")
    metric = sel.cv["metric"]
    sel.metrics[metric] = dummy.metrics[metric]  # the "model" scores exactly like the dummy
    out = methodology_checklist(ctx, MethodologyChecklistInput())
    bad = {c.id for c in out.checks if not c.passed and c.critical}
    assert "baseline_beaten" in bad and out.passed is False


def test_cv_that_touched_more_than_the_train_rows_fails(honest):
    state, ctx = honest
    e = state.experiments[1]
    state.experiments[1] = e.model_copy(update={"cv": {**e.cv, "n_rows": e.cv["n_rows"] + 80}})
    out = methodology_checklist(ctx, MethodologyChecklistInput())
    assert {c.id for c in out.checks if not c.passed and c.critical} >= {"cv_on_train_only"}


def test_different_folds_fail(honest):
    state, ctx = honest
    e = state.experiments[1]
    state.experiments[1] = e.model_copy(update={"cv": {**e.cv, "fingerprint": "other"}})
    assert "same_folds" in {
        c.id for c in methodology_checklist(ctx, MethodologyChecklistInput()).checks if not c.passed
    }


def test_exceeding_the_tuning_budget_fails(small_run, runs_root):
    ctx = build(small_run, runs_root, trials=5)  # 5 trials were run
    out = methodology_checklist(ctx, MethodologyChecklistInput(agent_trial_cap=3))
    assert "tuning_budget_respected" in {c.id for c in out.checks if not c.passed and c.critical}
    ok = methodology_checklist(ctx, MethodologyChecklistInput(agent_trial_cap=5))
    assert next(c for c in ok.checks if c.id == "tuning_budget_respected").passed


def test_a_missing_overfit_report_fails(honest):
    state, ctx = honest
    state.tool_calls = [r for r in state.tool_calls if r.tool != "overfit_gap"]
    assert "overfit_reported" in {
        c.id for c in methodology_checklist(ctx, MethodologyChecklistInput()).checks if not c.passed
    }


def test_a_metric_that_does_not_match_the_task_fails(honest):
    state, ctx = honest
    state.goal.metric = "rmse"  # a regression metric for a binary task
    out = methodology_checklist(ctx, MethodologyChecklistInput())
    assert "metric_matches_task" in {c.id for c in out.checks if not c.passed and c.critical}


def test_a_selected_model_that_breaks_the_one_se_rule_fails(honest):
    state, ctx = honest
    # select the dummy-adjacent worst model instead of the leaderboard's pick
    worst = min(
        (e for e in state.experiments if e.model_family != "dummy"), key=lambda e: e.metrics[e.cv["metric"]]
    )
    best = next(e for e in state.experiments if e.selected)
    if worst is best:
        pytest.skip("only one non-dummy model")
    state.best_experiment_id = worst.id
    for e in state.experiments:
        e.selected = e.id == worst.id
    assert "selection_rule_followed" in {
        c.id for c in methodology_checklist(ctx, MethodologyChecklistInput()).checks if not c.passed
    }


def test_a_feature_spec_that_never_beat_the_baseline_is_not_justified(run2, runs_root):
    ctx = build(run2, runs_root, spec=FeatureSpec(steps=[InteractionOp(columns=["x1", "x2"])]))
    out = methodology_checklist(ctx, MethodologyChecklistInput())
    just = next(c for c in out.checks if c.id == "feature_spec_justified")
    assert not just.passed and just.critical and "No evaluate_feature_set_cv result" in just.detail


# ---- the Critic's verdict rules (the validator, with the real checklist results) ---------------------------------
def verdict(**kw):
    base = {
        "verdict": "sign_off",
        "reason": "",
        "findings": [
            {
                "category": "critique",
                "severity": "info",
                "title": "Review",
                "detail": "Checked the run.",
                "evidence": [{"output_id": "x-001", "field": "summary"}],
            }
        ],
    }
    return CriticVerdict.model_validate({**base, **kw})


def run_checks(state, ctx):
    from dsagent.agents.critic import run_checklists

    return run_checklists(ctx)


def test_the_validator_refuses_to_sign_off_while_a_critical_check_fails(small_run, runs_root):
    exclude(small_run, "flag")
    ctx = build(small_run, runs_root, spec=FeatureSpec())  # leaks `flag` into the spec: critical failure
    small_run.plan = validate_plan(Plan(steps=[PlanStep(id="a", kind=StepKind.modeling, agent="")]))
    results = run_checks(small_run, ctx)
    assert "excluded_not_in_spec" in failed_critical(results)
    val = make_validator(small_run, ctx, results, RefResolver(ctx.paths, small_run))
    # the placeholder evidence points at a real output so only the verdict rule can fail
    lb = next(r.output_id for r in small_run.tool_calls if r.tool == "leaderboard")
    ev = {"evidence": [{"output_id": lb, "field": "summary"}]}
    base = verdict(findings=[{**verdict().findings[0].model_dump(), **ev}])
    assert any("cannot sign off" in p for p in val(base))
    assert val(base.model_copy(update={"verdict": "block", "reason": "Leak in the spec."})) == []
    reopen = base.model_copy(update={"verdict": "reopen", "reopen_step": "modeling", "reason": "Redo."})
    assert val(reopen) == []
    small_run.reopens.append(
        __import__("dsagent.core.state", fromlist=["Reopen"]).Reopen(
            step_id="a", kind=StepKind.modeling, reason="r"
        )
    )
    assert any("no reopen is left" in p for p in val(reopen))


def test_blocking_without_a_failed_critical_check_is_refused(honest):
    state, ctx = honest
    state.plan = validate_plan(Plan(steps=[PlanStep(id="a", kind=StepKind.modeling, agent="")]))
    results = run_checks(state, ctx)
    assert failed_critical(results) == []
    val = make_validator(state, ctx, results, RefResolver(ctx.paths, state))
    lb = next(r.output_id for r in state.tool_calls if r.tool == "leaderboard")
    f = {**verdict().findings[0].model_dump(), "evidence": [{"output_id": lb, "field": "summary"}]}
    ok = verdict(findings=[f])
    assert val(ok) == []
    assert any(
        "nothing to block" in p for p in val(ok.model_copy(update={"verdict": "block", "reason": "x"}))
    )
    # a reopen needs a step that exists in the plan
    r = ok.model_copy(update={"verdict": "reopen", "reopen_step": "explain", "reason": "x"})
    assert any("no explain step" in p for p in val(r))


def test_checklist_tools_are_registered_with_the_critic_and_need_a_persisted_run(train_ctx):
    assert {"verify_numbers", "leakage_checklist", "methodology_checklist"} <= set(CRITIC_SPEC.allowed_tools)
    with pytest.raises(RuntimeError, match="persisted run"):
        verify_numbers(train_ctx, VerifyNumbersInput())
