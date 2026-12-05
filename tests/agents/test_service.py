"""The service layer the UI calls: start a run in a thread, poll it, load the results. Fake LLM, no network."""

from __future__ import annotations

import json
import threading
import time

import pytest

from dsagent import service
from dsagent.service import ServiceError
from tests.agents.conftest import make_llm
from tests.agents.fakes import GOAL, LEAK, PipelineBrain
from tests.agents.test_graph_e2e import small_limits


@pytest.fixture
def svc(tmp_path, keys):
    """Point the service at a temp runs root and restore the defaults afterwards."""
    before = (service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir)
    service.configure(runs_root=tmp_path / "runs", evals_root=tmp_path / "evals")
    yield service
    service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir = before


class Gated(PipelineBrain):
    """A brain that holds its first request until released, so a test can observe a RUNNING run."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gate = threading.Event()
        self.entered = threading.Event()

    def __call__(self, **kw):
        self.entered.set()
        assert self.gate.wait(60), "test forgot to release the gate"
        return super().__call__(**kw)


def start(svc, bench_dir, brain, **kw):
    return svc.start_run(
        bench_dir / "leaky_churn.csv",
        GOAL,
        profile="dev",
        llm=make_llm(brain, "svc"),
        limits=small_limits(),
        **kw,
    )


def test_start_poll_and_load_a_full_run(svc, bench_dir):
    brain = Gated(leak_severity="high", review="none")  # the Phase 4 failure mode, through the service
    run_id = start(svc, bench_dir, brain)
    assert run_id and svc.active_run() == run_id

    # while the first LLM request is held, the run is visibly running in the planning stage
    assert brain.entered.wait(60)
    st = svc.get_status(run_id)
    assert st.state == "running" and not st.done
    assert st.current_stage == "plan" and st.current_label == "Principal: plan"
    assert [s.status for s in st.stages][:2] == ["running", "pending"]
    with pytest.raises(ServiceError, match="still in progress"):
        start(svc, bench_dir, PipelineBrain())  # one run at a time

    brain.gate.set()
    assert svc.wait(run_id, 600)
    st = svc.get_status(run_id)
    assert st.state == "finished" and st.done and st.signed_off and st.error is None
    assert [s.status for s in st.stages] == ["done"] * 9
    assert st.tokens_in > 0 and st.tokens_out > 0 and st.requests == len(brain.requests) and st.elapsed_s > 0
    assert st.n_tools == len([t for t in st.tools]) or st.n_tools > len(
        st.tools
    )  # feed is capped, count is not
    tools = {t.tool for t in st.tools}
    assert tools & {"render_report", "final_holdout_evaluation", "leakage_checklist"}
    assert all(t.agent_label for t in st.tools)
    assert any("Policy excluded" in n for n in st.notes)

    res = svc.load_results(run_id)
    h = res.headline
    assert h["critic_signoff"] and h["final_evaluated"] and h["metric"] == "roc_auc"
    assert h["cv_mean"] is not None and h["test_score"] is not None and h["baseline"] == 0.5
    assert h["n_excluded"] == 1 and res.excluded_columns == [LEAK] and res.policy_excluded == [LEAK]
    # the LLM called the leak only "high" and decided nothing: the exclusion is a policy decision
    assert [f.severity for f in res.findings if f.category == "leakage"] == ["high"]
    assert [(d.kind, d.column) for d in res.decisions] == [("policy", LEAK)]
    assert "{{" not in (res.executive_summary or "") and res.executive_summary
    assert all("{{" not in f.detail and "{{" not in f.title for f in res.findings)
    assert res.models["selected_family"] and res.models["rows"] and res.models["bar_figure"]
    assert set(res.models["diagnostics"]) == {"confusion_matrix_cv", "roc_curve"}
    assert res.tuning["curves"] and res.tuning["learning_curve"] and res.tuning["optuna"]["history_figure"]
    assert res.explain["bar_figure"] and res.explain["beeswarm_figure"] and res.explain["local"]
    assert "Predicted" in res.explain["local"][0]["sentence"]
    names = [c["name"] for c in res.critic["checklists"]]
    assert names == ["verify_numbers", "leakage_checklist", "methodology_checklist", "leakage_after_final"]
    leak = next(c for c in res.critic["checklists"] if c["name"] == "leakage_checklist")
    assert any(c["id"] == "mandatory_exclusions_enforced" and c["passed"] for c in leak["checks"])
    assert res.report == {
        "report.md": True, "report.html": True, "state.json": True,
        "model_validation.md": True, "model_validation.html": True,
    }  # fmt: skip
    assert res.logs["per_agent"] and res.logs["tool_calls"] and res.logs["totals"]["requests"] == st.requests
    assert any(e["type"] == "policy" for e in res.logs["events"])

    assert b"Executive summary" in svc.read_run_file(run_id, "report.md")
    assert json.loads(svc.read_run_file(run_id, "state.json"))["run_id"] == run_id
    with pytest.raises(ServiceError):
        svc.read_run_file(run_id, "../../etc/passwd")

    rows = svc.list_runs()
    assert [r.run_key for r in rows] == [run_id]
    assert rows[0].state == "finished" and rows[0].signed_off and rows[0].has_report
    assert rows[0].goal == GOAL and rows[0].target == "churned"


def test_a_crashing_run_is_reported_not_raised(svc, bench_dir):
    def boom(**kw):
        raise RuntimeError("provider exploded")

    run_id = svc.start_run(
        bench_dir / "leaky_churn.csv", GOAL, profile="dev", llm=make_llm(boom, "svc"), limits=small_limits()
    )
    svc.wait(run_id, 120)
    st = svc.get_status(run_id)
    assert st.done and st.state in ("failed", "stopped")
    assert st.stop_reason or st.error
    assert not st.signed_off


def test_bad_requests_are_refused_up_front(svc, bench_dir, tmp_path):
    with pytest.raises(ServiceError, match="not found"):
        svc.start_run(tmp_path / "nope.csv", GOAL)
    with pytest.raises(ServiceError, match="goal"):
        svc.start_run(bench_dir / "leaky_churn.csv", "   ")
    with pytest.raises(ServiceError, match="unknown profile"):
        svc.start_run(bench_dir / "leaky_churn.csv", GOAL, profile="nope")
    with pytest.raises(ServiceError, match="unknown run"):
        svc.get_status("does-not-exist")
    assert svc.active_run() is None


def test_dataset_columns_uploads_and_profiles(svc, bench_dir, tmp_path):
    prev = svc.dataset_columns(bench_dir / "leaky_churn.csv")
    assert [c.name for c in prev.columns][-1] == "churned" and prev.n_columns == 7
    dest = svc.save_upload("my data (1).csv", (bench_dir / "leaky_churn.csv").read_bytes())
    assert dest.exists() and dest.parent.name == "_uploads" and dest.suffix == ".csv"
    assert svc.dataset_columns(dest).n_columns == 7
    with pytest.raises(ServiceError, match="unsupported"):
        svc.save_upload("notes.docx", b"x")
    names = [p.name for p in svc.list_profiles()]
    assert names == ["autopilot", "claude_dev", "claude", "backup", "dev"]
    assert all(p.hint for p in svc.list_profiles())
    assert "ANTHROPIC" not in json.dumps([p.model_dump() for p in svc.list_profiles()]).replace(
        "ANTHROPIC_API_KEY", ""
    )


def test_benchmarks_and_evals_listing(svc, bench_dir, tmp_path):
    service.configure(data_dir=bench_dir)
    names = {b.name for b in svc.list_benchmarks()}
    assert {"leaky_churn", "temporal_default", "clean_housing"} <= names
    ev = tmp_path / "evals" / "demo"
    (ev / "runs").mkdir(parents=True)
    (ev / "scorecard.json").write_text(
        json.dumps({"eval_id": "demo", "n_runs": 3, "total_cost_usd": 0.1, "profiles": {"claude_dev": {}},
                    "headline": {"profile": "claude_dev", "lines": ["a headline"]}}),
        encoding="utf-8",
    )  # fmt: skip
    (tmp_path / "evals" / "empty").mkdir()
    listed = {e.eval_id: e for e in svc.list_evals()}
    assert listed["demo"].has_scorecard and listed["demo"].headline == ["a headline"]
    assert not listed["empty"].has_scorecard
    assert svc.load_eval("demo")["n_runs"] == 3
    with pytest.raises(ServiceError):
        svc.load_eval("empty")


def test_eval_runs_are_addressed_by_key(svc, bench_dir):
    run_id = start(svc, bench_dir, PipelineBrain(review="none", plan_steps=["modeling"]))
    svc.wait(run_id, 600)
    # copy it into an eval folder: the same run must be reachable through its eval key
    import shutil

    src = svc.runs_root() / run_id
    dst = svc.evals_root() / "e1" / "runs" / run_id
    shutil.copytree(src, dst)
    key = f"eval:e1/{run_id}"
    assert key in svc.eval_run_keys("e1")
    assert svc.load_results(key).headline["final_evaluated"] is True
    assert {r.source for r in svc.list_runs()} == {"runs", "eval:e1"}
    assert [r.run_key for r in svc.list_runs(include_evals=False)] == [run_id]


def test_status_never_blocks_the_engine_on_windows_file_replace(svc, bench_dir):
    """The UI polls state.json while the engine rewrites it after every tool call (os.replace)."""
    run_id = start(svc, bench_dir, PipelineBrain())
    stop = threading.Event()
    errors: list[Exception] = []

    def poll():
        while not stop.is_set():
            try:
                svc.get_status(run_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
            time.sleep(0.01)

    t = threading.Thread(target=poll)
    t.start()
    try:
        assert svc.wait(run_id, 600)
    finally:
        stop.set()
        t.join()
    assert not errors and svc.get_status(run_id).state == "finished"
