"""The whole graph (intake -> plan -> audit -> review -> features -> models -> explain -> critic -> final
evaluation -> report) with a scripted fake LLM. No network. Every reference the fake writes points at a real saved
tool output, so everything the pipeline records is genuinely checked by the real validators.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dsagent.agents.graph import run_agents
from dsagent.agents.tracing import read_trace
from dsagent.core.config import load_limits
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefResolver, find_bare_numbers
from dsagent.core.state import load_state
from dsagent.tools.critique import names_for_run
from tests.agents.conftest import make_llm, offered_tools
from tests.agents.fakes import GOAL, LEAK, PipelineBrain, n_assistant, user_text

PIPELINE_NODES = [
    "intake",
    "principal_plan",
    "data_auditor",
    "data_auditor",
    "principal_review",
    "feature_engineer",
    "model_builder",
    "model_builder",
    "explainer",
    "critic",
    "final_evaluation",
    "report",
    "finish",
]


def small_limits(**agent_kw):
    lim = load_limits()
    return lim.model_copy(
        update={
            "tuning": lim.tuning.model_copy(update={"agent_max_trials": 3}),  # keep Optuna tiny in tests
            "split": lim.split.model_copy(update={"cv_folds": 3}),  # and CV cheap
            "agents": lim.agents.model_copy(update=agent_kw),
        }
    )


def go(bench_dir, tmp_path, brain, run_id="e2e", limits=None, **kw):
    llm = make_llm(brain, run_id)
    return run_agents(
        bench_dir / "leaky_churn.csv",
        GOAL,
        llm=llm,
        runs_root=tmp_path,
        run_id=run_id,
        limits=limits or small_limits(),
        **kw,
    )


@pytest.fixture(scope="module")
def full_run(bench_dir, tmp_path_factory, monkeypatch_module):
    monkeypatch_module.setenv("GROQ_API_KEY", "x")
    monkeypatch_module.setenv("GEMINI_API_KEY", "x")
    monkeypatch_module.delenv("ANTHROPIC_API_KEY", raising=False)
    root = tmp_path_factory.mktemp("e2e")
    brain = PipelineBrain()
    return go(bench_dir, root, brain), brain, root


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


# ---- the happy path ------------------------------------------------------------------------------------
def test_full_pipeline_runs_in_order_and_finishes_cleanly(full_run):
    res, brain, root = full_run
    s = res.state
    assert [
        e["node"] for e in read_trace(RunPaths.for_run("e2e", root).trace_jsonl) if e["type"] == "node"
    ] == (PIPELINE_NODES)
    assert s.stop_reason == "all runnable steps are done"
    assert [(x.kind.value, x.status) for x in s.plan.steps] == [
        ("profile", "done"),
        ("quality", "done"),
        ("features", "done"),
        ("modeling", "done"),
        ("tuning", "done"),
        ("explain", "done"),
        ("critique", "done"),
        ("final_evaluation", "done"),
        ("report", "done"),
    ]
    assert (
        sum("closed prediction chain" in n for n in s.plan.notes) == 5
    )  # tuning, explain, critique, final_evaluation, report
    assert s.critic_signoff is True and s.reopens == []
    assert not [w for w in s.warnings if w.code != "LLM_FALLBACK"], s.warnings
    assert brain.turn_starts.count("submit_critique") == 1


def test_the_leaked_column_is_excluded_everywhere(full_run):
    res, *_ = full_run
    s = res.state
    assert s.excluded_columns() == [LEAK]
    spec = s.feature_spec
    assert spec is not None
    assert any(st["op"] == "drop" and LEAK in st["columns"] for st in spec["steps"])  # code added the drop
    # nothing in the run was trained on it: every experiment used the final spec
    from dsagent.tools.features import FeatureSpec

    assert {e.feature_spec_id for e in s.experiments} == {FeatureSpec.model_validate(spec).spec_id}
    # the leak would have made the model near perfect; an honest churn model is nowhere near that
    final = [r for r in s.tool_calls if r.tool == "final_holdout_evaluation"]
    assert len(final) == 1 and final[0].agent == "principal"


def test_experiments_are_recorded_and_the_selected_one_is_the_leaderboards_pick(full_run):
    res, _, root = full_run
    s = res.state
    families = {e.model_family for e in s.experiments}
    assert {"dummy", "linear", "random_forest", "lightgbm", "xgboost"} <= families
    best = next(e for e in s.experiments if e.id == s.best_experiment_id)
    assert best.selected and best.ref and [e for e in s.experiments if e.selected] == [best]
    lb_id = [r.output_id for r in s.tool_calls if r.tool == "leaderboard"][-1]
    from dsagent.core.outputs import load_output

    lb = load_output(RunPaths.for_run("e2e", root), lb_id)["output"]
    assert lb["selected_ref"] == best.ref
    assert all(e.cv["n_rows"] == s.dataset.split.n_train for e in s.experiments)  # CV on train only


def test_held_out_split_is_read_exactly_once_and_only_by_the_final_evaluation(full_run):
    res, _, root = full_run
    s = res.state
    assert s.dataset.split.final_eval_done is True
    tools = [(r.tool, r.agent) for r in s.tool_calls]
    assert tools.count(("final_holdout_evaluation", "principal")) == 1
    # after the final evaluation only the after-final leakage check, the code export and the report ran
    i = tools.index(("final_holdout_evaluation", "principal"))
    assert [t for t, _ in tools[i + 1 :]] == [
        "leakage_checklist",
        "save_final_model",  # reuses the model the final evaluation refit; never reads the test split again
        "export_pipeline_code",
        "render_report",
        "render_validation_doc",  # built from saved outputs only, after the run ends
    ]
    assert (root / "e2e" / "export" / "pipeline.py").exists()  # no test-split access needed for the export
    assert load_state("e2e", root).dataset.split.final_eval_done is True


def test_every_tool_call_carries_its_agent_and_all_agents_were_used(full_run):
    res, *_ = full_run
    by_agent: dict[str, set[str]] = {}
    for r in res.state.tool_calls:
        by_agent.setdefault(r.agent, set()).add(r.tool)
    assert by_agent["feature_engineer"] == {"evaluate_feature_set_cv"}
    assert {
        "baseline",
        "train_cv",
        "leaderboard",
        "overfit_gap",
        "validation_curve",
        "optuna_search",
        # diagnostics for the UI, run in code while the in-memory CV results exist
        "confusion_matrix_cv",
        "roc_curve",
        "optuna_plots",
        "learning_curve",
    } <= by_agent["model_builder"]
    assert {"shap_global", "shap_local", "shap_bar", "shap_beeswarm"} == by_agent["explainer"]
    assert {"verify_numbers", "leakage_checklist", "methodology_checklist"} == by_agent["critic"]
    assert {"final_holdout_evaluation", "render_report"} <= by_agent["principal"]
    assert all(r.ok for r in res.state.tool_calls)


# ---- the Critic's checklists on the real run -------------------------------------------------------------
def test_the_critic_signed_off_because_every_critical_check_passed(full_run):
    res, _, root = full_run
    s = res.state
    from dsagent.core.outputs import load_output

    paths = RunPaths.for_run("e2e", root)
    outs: dict = {}
    for (
        r
    ) in s.tool_calls:  # the Critic's own run of each checklist (the first of each; leakage runs again after)
        if r.tool in ("verify_numbers", "leakage_checklist", "methodology_checklist") and r.agent == "critic":
            outs.setdefault(r.tool, load_output(paths, r.output_id)["output"])
    for name, o in outs.items():
        assert o["passed"] is True, (name, [c for c in o["checks"] if not c["passed"]])
    ids = {c["id"] for c in outs["methodology_checklist"]["checks"]}
    assert {
        "baseline_beaten",
        "cv_on_train_only",
        "same_folds",
        "tuning_budget_respected",
        "overfit_reported",
        "metric_matches_task",
        "selection_rule_followed",
        "feature_spec_justified",
    } <= ids
    tune = next(c for c in outs["methodology_checklist"]["checks"] if c["id"] == "tuning_budget_respected")
    assert "budget is 3" in tune["detail"]  # the code-driven battery asks for exactly the remaining budget
    leak = {c["id"] for c in outs["leakage_checklist"]["checks"]}
    assert {"excluded_not_in_spec", "critical_leakage_excluded", "test_split_untouched"} <= leak


# ---- the report ------------------------------------------------------------------------------------------
def test_the_report_exists_has_every_section_and_no_unresolved_refs(full_run):
    res, _, root = full_run
    d = RunPaths.for_run("e2e", root).dir
    html, md = (d / "report.html").read_text(encoding="utf-8"), (d / "report.md").read_text(encoding="utf-8")
    assert "{{ref" not in html and "{{ref" not in md
    for heading in (
        "Executive summary",
        "Data issues and decisions",
        "Feature engineering",
        "Model comparison",
        "Tuning recommendations",
        "What drives the predictions (SHAP)",
        "Cross-validation vs held-out test",
        "Critic review",
        "Run statistics",
    ):
        assert heading in md and heading in html, heading
    assert LEAK in md and "lightgbm" in md.lower()
    assert "Plotly.newPlot" in html  # the charts are embedded
    arts = {a.path for a in res.state.artifacts}
    assert {"report.html", "report.md"} <= arts and any(
        p.startswith("artifacts/validation_curve") for p in arts
    )
    assert (d / "artifacts").is_dir() and list((d / "artifacts").glob("validation_curve-*.json"))
    assert "n/a" not in md.split("## Cross-validation vs held-out test")[1].split("## Critic")[0]


def test_llm_prose_in_the_report_has_no_bare_numbers(full_run):
    res, _, root = full_run
    s = res.state
    paths = RunPaths.for_run("e2e", root)
    names = names_for_run(s, paths)
    resolver = RefResolver(paths, s)
    prose = (
        [f.title for f in s.findings] + [f.detail for f in s.findings] + [d.rationale for d in s.decisions]
    )
    assert prose
    for text in prose:
        assert find_bare_numbers(text, names) == [], text
        resolver.resolve(text)  # and every placeholder resolves
    md = (paths.dir / "report.md").read_text(encoding="utf-8")
    summary = md.split("## Executive summary")[1].split("| Key result")[0]
    assert re.search(r"\d\.\d+", summary)  # numbers are present... because the refs were filled in


# ---- accounting ------------------------------------------------------------------------------------------
def test_usage_is_split_per_agent_and_trace_events_carry_tokens(full_run):
    res, brain, root = full_run
    u = res.state.llm_usage
    assert u["requests"] == len(brain.requests) == res.llm.usage.requests
    assert set(u["by_role"]) == {
        "principal",
        "data_auditor",
        "feature_engineer",
        "model_builder",
        "explainer",
        "critic",
    }
    assert sum(b["requests"] for b in u["by_role"].values()) == u["requests"]
    assert sum(b["tokens"] for b in u["by_role"].values()) == u["prompt_tokens"] + u["completion_tokens"]
    assert u["by_profile"]["dev"]["requests"] == u["requests"]
    ev = [e for e in read_trace(RunPaths.for_run("e2e", root).trace_jsonl) if e["type"] == "llm"]
    assert all(e["tokens_in"] > 0 and e["tokens_out"] > 0 and "cost_usd" in e for e in ev)
    assert sum(e["tokens_in"] + e["tokens_out"] for e in ev) == u["prompt_tokens"] + u["completion_tokens"]


def test_prompts_stay_small_and_never_contain_rows_or_hashes(full_run):
    res, brain, _ = full_run
    sha, tsha = res.state.dataset.sha256, res.state.dataset.split.test_sha256
    for kw in brain.requests:
        text = json.dumps(kw["messages"])
        assert sha not in text and tsha not in text
        assert len(text) < 16_000  # ~4k tokens, even with ten tool results in the turn
    biggest = max(len(m["content"]) for kw in brain.requests for m in kw["messages"] if m["role"] == "tool")
    assert biggest <= 4 * res.state.limits.agents.max_tool_result_tokens


# ---- feature engineering ----------------------------------------------------------------------------------
def test_a_spec_that_reads_the_excluded_column_is_rejected_and_corrected(keys, bench_dir, tmp_path):
    brain = PipelineBrain(fe="sneak_leak")
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert s.critic_signoff and s.stop_reason == "all runnable steps are done"
    rejected = [
        e
        for e in read_trace(RunPaths.for_run("e2e", tmp_path).trace_jsonl)
        if e["type"] == "tool" and e.get("rejected") == "rejected_by_hook"
    ]
    assert len(rejected) == 1 and LEAK in rejected[0]["error"]
    from dsagent.tools.features import FeatureSpec, spec_input_columns

    spec = FeatureSpec.model_validate(s.feature_spec)
    assert LEAK not in spec_input_columns(spec, list(s.dataset.columns), s.dataset.target)


def test_the_baseline_spec_is_kept_unless_a_candidate_beats_it_by_one_standard_error(
    keys, bench_dir, tmp_path
):
    res = go(bench_dir, tmp_path, PipelineBrain(fe="baseline"))
    from dsagent.tools.critique import baseline_spec_id
    from dsagent.tools.features import FeatureSpec

    s = res.state
    assert FeatureSpec.model_validate(s.feature_spec).spec_id == baseline_spec_id(s)
    assert s.critic_signoff


# ---- the Critic: reopen once, then sign off -------------------------------------------------------------
def test_critic_reopens_one_step_once_then_signs_off(keys, bench_dir, tmp_path):
    brain = PipelineBrain(
        critic=[
            {"verdict": "reopen", "reopen_step": "explain", "reason": "Look at the explanation again."},
            {"verdict": "sign_off"},
        ]
    )
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert s.critic_signoff is True and s.stop_reason == "all runnable steps are done"
    assert [(r.kind.value, r.reason) for r in s.reopens] == [("explain", "Look at the explanation again.")]
    # the explanation and the critique ran twice; everything before them once
    starts = brain.turn_starts
    assert starts.count("submit_explanation") == 2 and starts.count("submit_critique") == 2
    assert (
        starts.count("submit_features")
        == starts.count("submit_modeling")
        == starts.count("submit_tuning")
        == 1
    )
    assert starts.count("submit_audit") == 2  # profile and quality, once each
    # the held-out split was still read exactly once, after the final sign-off
    assert [r.tool for r in s.tool_calls].count("final_holdout_evaluation") == 1
    # findings of the redone steps were replaced, not duplicated; ids stay unique
    assert sum(1 for f in s.findings if f.agent == "explainer") == 1
    assert sum(1 for f in s.findings if f.agent == "critic") == 1
    ids = [f.id for f in s.findings]
    assert len(ids) == len(set(ids))
    md = (RunPaths.for_run("e2e", tmp_path).dir / "report.md").read_text(encoding="utf-8")
    assert "reopened step" in md and "Look at the explanation again." in md
    assert s.graph_steps <= s.limits.agents.max_graph_steps


REASON_FEATURES = "Engineered ratios look unstable: rebuild the features with plain aggregates only."


def _prompts_for(brain, submit: str) -> list[str]:
    """The first user prompt of each turn of the agent that submits with ``submit``."""
    return [
        user_text(kw)
        for kw in brain.requests
        if offered_tools(kw) and submit in offered_tools(kw) and n_assistant(kw) == 0
    ]


def test_critic_reopen_reason_and_evidence_reach_the_reopened_feature_engineer(keys, bench_dir, tmp_path):
    brain = PipelineBrain(
        critic=[
            {"verdict": "reopen", "reopen_step": "features", "reason": REASON_FEATURES},
            {"verdict": "sign_off"},
        ]
    )
    s = go(bench_dir, tmp_path, brain).state
    assert s.critic_signoff is True and [r.kind.value for r in s.reopens] == ["features"]
    assert s.reopens[0].evidence  # the Critic's cited evidence is kept with the reopen
    first, second = _prompts_for(brain, "submit_features")[:2]
    assert REASON_FEATURES not in first and "The Critic sent this step back" not in first
    assert f"The Critic sent this step back. Reason: {REASON_FEATURES}" in second
    for e in s.reopens[0].evidence:
        assert f"{e.output_id}.{e.field}" in second
    # nobody else gets the note (modeling is redone too, but it was not the reopened step)
    assert all("The Critic sent this step back" not in p for p in _prompts_for(brain, "submit_modeling"))
    events = read_trace(RunPaths.for_run("e2e", tmp_path).trace_jsonl)
    (reopen,) = [e for e in events if e["type"] == "reopen"]
    assert reopen["reason"] == REASON_FEATURES and reopen["step"] == "features"
    (ctx_ev,) = [e for e in events if e["type"] == "reopen_context"]
    assert ctx_ev["agent"] == "feature_engineer" and REASON_FEATURES in ctx_ev["note"]


def test_critic_reopen_reason_reaches_the_reopened_explainer(keys, bench_dir, tmp_path):
    reason = "Explain why the top feature dominates."
    brain = PipelineBrain(
        critic=[{"verdict": "reopen", "reopen_step": "explain", "reason": reason}, {"verdict": "sign_off"}]
    )
    go(bench_dir, tmp_path, brain)
    first, second = _prompts_for(brain, "submit_explanation")
    assert reason not in first and f"Reason: {reason}" in second


@pytest.mark.slow
def test_reopening_modeling_redoes_models_and_tuning_with_a_fresh_trial_budget(keys, bench_dir, tmp_path):
    brain = PipelineBrain(
        critic=[
            {"verdict": "reopen", "reopen_step": "modeling", "reason": "Re-check the model comparison."},
            {"verdict": "sign_off"},
        ]
    )
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    starts = brain.turn_starts
    assert s.critic_signoff is True and s.stop_reason == "all runnable steps are done"
    assert starts.count("submit_modeling") == starts.count("submit_tuning") == 2
    assert starts.count("submit_explanation") == starts.count("submit_critique") == 2
    assert starts.count("submit_features") == 1
    # each pass spent its own Optuna budget (3 trials), and the methodology check counts only the current pass
    paths = RunPaths.for_run("e2e", tmp_path)
    assert len([r for r in s.tool_calls if r.tool == "optuna_search"]) == 2
    assert s.pass_start() > 0
    assert sum(1 for f in s.findings if f.agent == "model_builder" and f.category == "model") == 2
    assert len({e.ref for e in s.experiments}) == len(s.experiments)  # no stale experiments from pass one
    md = (paths.dir / "report.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^### \w+: n_estimators", md, re.M)) == 1  # only the current pass's curves


def test_a_second_reopen_is_refused_by_the_validator_and_the_critic_must_decide(keys, bench_dir, tmp_path):
    again = {"verdict": "reopen", "reopen_step": "explain", "reason": "One more look."}
    brain = PipelineBrain(
        critic=[
            {"verdict": "reopen", "reopen_step": "explain", "reason": "Look again."},
            again,  # refused: max_reopens is 1
            {"verdict": "sign_off"},
        ]
    )
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert len(s.reopens) == 1 and s.critic_signoff is True
    refused = [
        m["content"]
        for kw in brain.requests
        for m in kw["messages"]
        if m["role"] == "tool" and "no reopen is left" in m["content"]
    ]
    assert refused


# ---- the leak guard: exclusions come from TOOL outputs, not from LLM severities --------------------------
def test_leak_labelled_high_and_not_excluded_by_the_llm_is_still_excluded_by_policy(
    keys, bench_dir, tmp_path
):
    """The Phase 4 temporal_default failure: the auditor found the leak, the LLM labelled it only "high", and the
    Principal recorded no exclusion. Policy (from the screen's own critical flag) excludes it anyway."""
    brain = PipelineBrain(leak_severity="high", review="none")
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert [f.severity for f in s.findings if f.category == "leakage"] == [
        "high"
    ]  # the LLM under-labelled it
    assert not [d for d in s.decisions if d.agent == "principal"]  # and decided nothing
    pol = [d for d in s.decisions if d.agent == "policy"]
    assert [(d.column, d.action, d.status) for d in pol] == [(LEAK, "exclude_column", "approved")]
    assert pol[0].evidence and pol[0].evidence[0].output_id.startswith("single_feature_leakage_screen-")
    assert s.excluded_columns() == [LEAK] and s.policy_excluded_columns() == [LEAK]
    assert s.critic_signoff and s.stop_reason == "all runnable steps are done"
    spec = s.feature_spec
    assert any(st["op"] == "drop" and LEAK in st["columns"] for st in spec["steps"])
    events = [e for e in read_trace(RunPaths.for_run("e2e", tmp_path).trace_jsonl) if e["type"] == "policy"]
    assert len(events) == 1 and events[0]["columns"] == [LEAK]


def test_critic_blocks_when_the_policy_exclusion_is_missing_even_though_the_llm_said_high(
    keys, bench_dir, tmp_path, monkeypatch
):
    """Independent line of defence: with the policy step disabled the leak is not excluded, and the Critic's
    check (recomputed from tool outputs, not from the LLM's "high") fails CRITICAL, so no sign-off."""
    import dsagent.agents.graph as graph

    monkeypatch.setattr(graph, "apply_policy_exclusions", lambda state, paths: [])
    brain = PipelineBrain(
        leak_severity="high",
        review="none",
        critic=[
            {"verdict": "sign_off"},  # refused: a critical check failed
            {"verdict": "block", "reason": "The leaked column is still available to the model."},
        ],
    )
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert s.excluded_columns() == [] and s.critic_signoff is False
    assert "mandatory_exclusions_enforced" in s.stop_reason
    assert "critical_leakage_excluded" not in s.stop_reason  # the LLM-severity check had passed vacuously
    assert s.dataset.split.final_eval_done is False


def test_the_principal_cannot_quietly_keep_a_policy_excluded_column(keys, bench_dir, tmp_path):
    """keep_column on a policy exclusion is refused by the validator (the fake keeps trying), so the review
    falls back to the autopilot recipe with a warning; the column stays excluded and the run completes."""
    brain = PipelineBrain(review="keep")
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert s.excluded_columns() == [LEAK] and s.critic_signoff
    assert any(r.step == "review" and r.kind == "fallback" and r.ok for r in s.recoveries)
    assert any(w.code == "STEP_FALLBACK" for w in s.warnings)
    assert not any(d.action == "override_keep" for d in s.decisions)
    told = "".join(m["content"] for kw in brain.requests for m in kw["messages"] if m["role"] == "tool")
    assert "excluded by policy" in told and "override_keep" in told


# ---- a failed critical check blocks the final evaluation -------------------------------------------------
def test_overriding_a_critical_leak_blocks_the_final_evaluation(keys, bench_dir, tmp_path):
    """The Principal records an explicit override_keep on the leaked column: the leakage checklist fails a
    CRITICAL check, the Critic cannot sign off (the validator refuses), blocks, and the held-out split is never
    opened. The override is recorded and highlighted, not hidden."""
    brain = PipelineBrain(
        review="override",
        critic=[
            {"verdict": "sign_off"},  # refused: a critical check failed
            {"verdict": "block", "reason": "The leaked column is still in the model."},
        ],
    )
    res = go(bench_dir, tmp_path, brain)
    s = res.state
    assert s.critic_signoff is False
    assert s.overridden_columns() == [LEAK] and s.excluded_columns() == []
    assert (
        "Critic blocked the final evaluation" in s.stop_reason
        and "critical_leakage_excluded" in s.stop_reason
    )
    assert s.dataset.split.final_eval_done is False
    assert not [r for r in s.tool_calls if r.tool == "final_holdout_evaluation"]
    assert not (RunPaths.for_run("e2e", tmp_path).dir / "report.html").exists()
    assert [x.status for x in s.plan.steps if x.kind.value in ("critique", "final_evaluation", "report")] == [
        "failed",
        "pending",
        "pending",
    ]
    assert any(w.code == "CRITIC_BLOCKED" for w in s.warnings)
    assert "cannot sign off" in "".join(
        m["content"] for kw in brain.requests for m in kw["messages"] if m["role"] == "tool"
    )


# ---- budgets -----------------------------------------------------------------------------------------------
def test_llm_budget_stops_the_run_cleanly(keys, bench_dir, tmp_path):
    brain = PipelineBrain()
    res = go(bench_dir, tmp_path, brain, limits=small_limits(max_llm_requests_per_run=9))
    assert len(brain.requests) == 9 and "budget" in res.state.stop_reason
    assert res.state.dataset.split.final_eval_done is False
    assert not (Path(tmp_path) / "e2e" / "report.html").exists()


def test_graph_step_budget_stops_the_run(keys, bench_dir, tmp_path):
    res = go(bench_dir, tmp_path, PipelineBrain(), limits=small_limits(max_graph_steps=5))
    nodes = [
        e["node"] for e in read_trace(RunPaths.for_run("e2e", tmp_path).trace_jsonl) if e["type"] == "node"
    ]
    assert nodes[:-1] == PIPELINE_NODES[:5] and nodes[-1] == "finish"  # five real nodes, then the clean stop
    assert "graph step budget" in res.state.stop_reason


# ---- Principal behaviour kept from phase 2 -----------------------------------------------------------------
def test_ambiguous_goal_asks_a_question_instead_of_guessing(keys, bench_dir, tmp_path):
    from tests.agents.conftest import Script, reply

    plan = {"target": None, "metric": None, "steps": [{"kind": "modeling"}], "questions": ["Which column?"]}
    script = Script(
        reply(("suggest_targets", {"goal_text": GOAL})),
        reply(("detect_task_type", {"target": "churned"})),
        reply(("list_metrics_for_task", {"task_type": "binary"})),
        reply(("submit_plan", plan)),
    )
    res = go(bench_dir, tmp_path, script)
    s = res.state
    assert s.dataset.target is None and s.dataset.split is None
    assert s.stop_reason.startswith("needs user input") and s.findings == []


def test_without_auto_approve_the_principals_decisions_wait_but_policy_exclusions_still_apply(
    keys, bench_dir, tmp_path
):
    res = go(bench_dir, tmp_path, PipelineBrain(), auto_approve=False)
    s = res.state
    assert [d.status for d in s.decisions if d.agent == "principal"] == ["pending_approval"]
    assert s.excluded_columns() == [LEAK]  # excluding is the safe action: policy needs no approval
    assert s.critic_signoff
