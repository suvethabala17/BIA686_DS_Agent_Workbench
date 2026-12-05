"""Eval harness: planning, resume, the budget guard and run classification. No LLM, no network."""

from __future__ import annotations

import pytest

from dsagent.evals.agent_eval import (
    BudgetExceeded,
    RunRecord,
    RunSpec,
    check_budget,
    estimate_cost,
    execute_run,
    goal_for,
    is_done,
    load_records,
    observed_cost_per_run,
    parse_datasets,
    pending_runs,
    plan_runs,
    run_eval,
)


def boom(msg="ValueError: boom"):
    def runner(*a, **k):
        raise RuntimeError(msg)

    return runner


NO_LLM = lambda profile, run_id, allow: None  # noqa: E731 - the fake runner never touches the LLM


def test_plan_is_profile_major_and_counts(manifest):
    plan = plan_runs(["claude_dev", "claude"], ["leaky_churn", "clean_housing"], 2)
    assert len(plan) == 8 and [s.profile for s in plan[:4]] == ["claude_dev"] * 4
    assert plan[0].key == "claude_dev__leaky_churn__r1" and "_" not in plan[0].run_id.replace("-", "")
    # the clustering datasets have their own eval (run_cluster_evals.py)
    assert parse_datasets("all", manifest) == [d.name for d in manifest.prediction()]
    assert "injection_leak" in parse_datasets("all", manifest)
    assert parse_datasets("leaky_churn, clean_housing", manifest) == ["leaky_churn", "clean_housing"]
    with pytest.raises(ValueError, match="unknown prediction dataset"):
        parse_datasets("nope", manifest)
    with pytest.raises(ValueError):
        plan_runs(["claude_dev"], ["leaky_churn"], 0)


def test_goal_is_neutral_and_never_leaks_the_planted_problem(manifest):
    for d in manifest.prediction():
        g = goal_for(d)
        assert d.target in g
        assert all(c not in g for p in d.planted for c in p.columns if c != d.target)
        assert d.description not in g


# ---- budget guard --------------------
def test_estimate_uses_defaults_then_observed_costs():
    plan = plan_runs(["claude_dev", "claude", "dev"], ["leaky_churn"], 2)
    est = estimate_cost(plan)
    assert est.n_runs == 6 and est.by_profile["dev"] == (2, 0.0)
    assert est.usd == pytest.approx(2 * 0.03 + 2 * 0.12)
    obs = {"claude_dev": 0.02}
    assert estimate_cost(plan, obs).by_profile["claude_dev"][1] == pytest.approx(2 * 0.02 * 1.25)


def test_budget_guard_aborts_when_the_estimate_is_above_the_limit():
    est = estimate_cost(plan_runs(["claude"], ["leaky_churn", "clean_housing"], 10))  # 20 x 0.12 = 2.40
    check_budget(est, 3.00)
    with pytest.raises(BudgetExceeded, match="above --max-usd"):
        check_budget(est, 2.00)
    est.spent = 0.70  # money already spent in this eval counts too
    with pytest.raises(BudgetExceeded):
        check_budget(est, 3.00)


def test_run_eval_aborts_before_running_anything_when_over_budget(bench_dir, tmp_path):
    calls = []
    plan = plan_runs(["claude"], ["leaky_churn"], 30)  # 30 x 0.12 = 3.60 > 3.00
    with pytest.raises(BudgetExceeded):
        run_eval(
            "e",
            plan,
            results_root=tmp_path,
            data_dir=bench_dir,
            runner=lambda *a, **k: calls.append(1),
            llm_factory=NO_LLM,
            echo=lambda s: None,
        )
    assert calls == [] and not (tmp_path / "e").exists()


def test_run_eval_prints_the_plan_and_estimate(bench_dir, tmp_path):
    lines: list[str] = []
    run_eval(
        "e",
        plan_runs(["claude_dev"], ["leaky_churn"], 2),
        results_root=tmp_path,
        data_dir=bench_dir,
        dry_run=True,
        echo=lines.append,
    )
    text = "\n".join(lines)
    assert "planned runs: 2" in text and "estimated cost: $0.06" in text


def test_budget_is_enforced_while_running_too(bench_dir, tmp_path, monkeypatch):
    import dsagent.evals.agent_eval as ae

    def fake_execute(spec, eval_dir, *a, **k):
        rec = RunRecord(
            key=spec.key,
            profile=spec.profile,
            dataset=spec.dataset,
            repeat=spec.repeat,
            run_id=spec.run_id,
            status="completed",
            seconds=1,
            cost_usd=0.9,
        )
        ae.result_path(eval_dir, spec).parent.mkdir(parents=True, exist_ok=True)
        ae.result_path(eval_dir, spec).write_text(rec.model_dump_json(), encoding="utf-8")
        return rec

    monkeypatch.setattr(ae, "execute_run", fake_execute)
    plan = plan_runs(
        ["claude_dev"], ["leaky_churn"], 5
    )  # estimate 5 x 0.03, but the real cost is 0.9 per run
    done = run_eval("e", plan, results_root=tmp_path, data_dir=bench_dir, max_usd=2.0, echo=lambda s: None)
    assert len(done) == 3  # 0.9, 1.8, 2.7 > 2.0 -> stop after the third
    assert len(pending_runs(tmp_path / "e", plan)) == 2  # the rest stays pending (resumable later)


# ---- resume --------------------
def test_interrupted_eval_resumes_and_skips_completed_runs(bench_dir, tmp_path):
    plan = plan_runs(["claude_dev"], ["leaky_churn", "clean_housing"], 2)
    seen: list[str] = []

    def runner(path, goal, *, run_id, **kw):
        seen.append(run_id)
        if len(seen) == 3:
            raise KeyboardInterrupt  # the eval is interrupted while run 3 is in flight
        raise RuntimeError("fake pipeline failure")  # runs 1-2 finish as recorded results (crashed)

    with pytest.raises(KeyboardInterrupt):
        run_eval(
            "e",
            plan,
            results_root=tmp_path,
            data_dir=bench_dir,
            runner=runner,
            llm_factory=NO_LLM,
            echo=lambda s: None,
        )
    eval_dir = tmp_path / "e"
    assert len(seen) == 3 and [is_done(eval_dir, s) for s in plan] == [True, True, False, False]
    # a half-written run folder (no result.json) must be redone, not skipped
    (eval_dir / "runs" / plan[2].run_id).mkdir(parents=True, exist_ok=True)
    (eval_dir / "runs" / plan[2].run_id / "junk.txt").write_text("partial")

    seen.clear()
    done = run_eval(
        "e",
        plan,
        results_root=tmp_path,
        data_dir=bench_dir,
        runner=lambda p, g, *, run_id, **k: seen.append(run_id) or (_ for _ in ()).throw(RuntimeError("x")),
        llm_factory=NO_LLM,
        echo=lambda s: None,
    )
    assert seen == [plan[2].run_id, plan[3].run_id]  # ONLY the unfinished ones ran
    assert not (eval_dir / "runs" / plan[2].run_id / "junk.txt").exists()
    assert len(done) == 2 and pending_runs(eval_dir, plan) == []
    # a third invocation has nothing to do
    assert (
        run_eval(
            "e",
            plan,
            results_root=tmp_path,
            data_dir=bench_dir,
            runner=boom(),
            llm_factory=NO_LLM,
            echo=lambda s: None,
        )
        == []
    )


def test_retry_failed_redoes_crashed_runs_only(bench_dir, tmp_path):
    plan = plan_runs(["claude_dev"], ["leaky_churn"], 1)
    run_eval(
        "e",
        plan,
        results_root=tmp_path,
        data_dir=bench_dir,
        runner=boom(),
        llm_factory=NO_LLM,
        echo=lambda s: None,
    )
    assert pending_runs(tmp_path / "e", plan) == []
    assert pending_runs(tmp_path / "e", plan, retry_failed=True) == plan


# ---- recording a failure as a result --------------------
def test_a_crash_is_recorded_not_raised(bench_dir, tmp_path, manifest):
    rec = execute_run(
        RunSpec("claude_dev", "leaky_churn", 1),
        tmp_path,
        manifest,
        bench_dir,
        runner=boom("kaboom"),
        llm_factory=NO_LLM,
    )
    assert rec.status == "crashed" and "kaboom" in rec.error
    assert load_records(tmp_path.parent, tmp_path.name) == [rec]  # result.json was written and reads back
    assert (tmp_path / "runs" / rec.run_id / "result.json").exists()


def test_a_rate_limit_is_recorded_as_a_result(bench_dir, tmp_path, manifest):
    rec = execute_run(
        RunSpec("dev", "leaky_churn", 1),
        tmp_path,
        manifest,
        bench_dir,
        runner=boom("RateLimitError: 429 tokens per day"),
        llm_factory=NO_LLM,
    )
    assert rec.status == "rate_limited" and "429" in rec.error


def test_observed_costs_only_count_finished_runs():
    def mk(p, c, st):
        return RunRecord(
            key="k", profile=p, dataset="d", repeat=1, run_id="r", status=st, seconds=1, cost_usd=c
        )  # noqa: E731
    obs = observed_cost_per_run(
        [
            mk("claude_dev", 0.02, "completed"),
            mk("claude_dev", 0.04, "incomplete"),
            mk("claude_dev", 9.0, "crashed"),
            mk("dev", 0.0, "completed"),
        ]
    )
    assert obs == {"claude_dev": pytest.approx(0.03)}
