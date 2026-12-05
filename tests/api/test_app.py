"""The dashboard API: start a run, poll it, read the results document, download the bundle, 404s.
Fake LLM, no network (the service runs the real agent graph around a scripted completion)."""

from __future__ import annotations

import ast
import io
import json
import shutil
import threading
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsagent import service
from dsagent.api.app import create_app
from tests.agents.conftest import make_llm
from tests.agents.fakes import GOAL, LEAK, PipelineBrain
from tests.agents.test_graph_e2e import small_limits

WEB = Path(__file__).resolve().parents[2] / "ui" / "web"


class Gated(PipelineBrain):
    """Holds its first request until released, so a test can look at a RUNNING run."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gate, self.entered = threading.Event(), threading.Event()

    def __call__(self, **kw):
        self.entered.set()
        assert self.gate.wait(120), "test forgot to release the gate"
        return super().__call__(**kw)


@pytest.fixture(scope="module")
def env(tmp_path_factory, bench_dir):
    """A service pointed at temp folders, an app whose runs use the fake LLM, and ONE finished leaky_churn run."""
    mp = pytest.MonkeyPatch()
    mp.setenv("GROQ_API_KEY", "x")
    mp.setenv("GEMINI_API_KEY", "x")
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    tmp = tmp_path_factory.mktemp("api")
    before = (service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir)
    service.configure(runs_root=tmp / "runs", evals_root=tmp / "evals", data_dir=bench_dir)
    brains: list = []

    def start_kwargs():
        brain = brains.pop(0) if brains else PipelineBrain(leak_severity="high", review="none")
        return {"llm": make_llm(brain, "api"), "limits": small_limits()}

    client = TestClient(create_app(start_kwargs=start_kwargs, web_dir=WEB))
    r = client.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev"})
    assert r.status_code == 201, r.text
    run_id = r.json()["run_id"]
    assert service.wait(run_id, 900)
    yield {"client": client, "run_id": run_id, "tmp": tmp, "bench": bench_dir, "brains": brains}
    service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir = before
    mp.undo()


@pytest.fixture
def client(env):
    return env["client"]


@pytest.fixture
def rid(env):
    return env["run_id"]


def strict(resp):
    """Parse as strict JSON: NaN / Infinity would be a bug for a browser."""
    return json.loads(resp.text, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c} in response"))


# ---- datasets / options -------------------------------------------------------------------------------------
def test_datasets_and_profiles(client):
    names = {b["name"] for b in strict(client.get("/api/datasets"))}
    assert {"leaky_churn", "clean_housing", "temporal_default"} <= names
    for b in client.get("/api/datasets").json():  # a clustering sample is the only kind without a target
        assert b["suggested_goal"] and (b["target"] is None) == (b["task_type"] == "clustering")
    profs = client.get("/api/profiles").json()
    assert [p["name"] for p in profs] == ["autopilot", "claude_dev", "claude", "backup", "dev"]
    assert all("hint" in p and "key_set" in p for p in profs)
    assert "x" not in {str(p.get("key_value")) for p in profs}  # a key is reported as set / not set, never shown


def test_inspect_a_benchmark_and_an_upload(client, env):
    info = strict(client.post("/api/datasets/inspect", data={"benchmark": "leaky_churn"}))
    assert info["n_rows"] == 4000 and info["n_columns"] == 7 and info["suggested_target"] == "churned"
    assert [c["name"] for c in info["columns"]][-1] == "churned"
    assert "churned" in [s["column"] for s in info["suggested_targets"]]
    assert info["suggested_goal"] and info["upload_id"] is None

    raw = (env["bench"] / "leaky_churn.csv").read_bytes()
    up = strict(client.post("/api/datasets/inspect", files={"file": ("my churn.csv", raw, "text/csv")}))
    assert up["n_columns"] == 7 and up["upload_id"].endswith("my_churn.csv") and up["n_rows"] == 4000


def test_bad_inputs_are_refused(client, env):
    raw = (env["bench"] / "leaky_churn.csv").read_bytes()
    assert client.post("/api/runs", data={"goal": GOAL}).status_code == 400  # no data at all
    both = client.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn"}, files={"file": ("a.csv", raw)})
    assert both.status_code == 400
    assert client.post("/api/runs", data={"goal": GOAL, "benchmark": "nope"}).status_code == 404
    assert client.post("/api/runs", data={"goal": "  ", "benchmark": "leaky_churn"}).status_code == 400
    assert client.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "zzz"}).status_code == 400
    assert client.post("/api/runs", data={"goal": GOAL, "upload_id": "../x.csv"}).status_code == 400
    assert client.post("/api/runs", data={"goal": GOAL, "upload_id": "gone.csv"}).status_code == 404
    bad = client.post("/api/datasets/inspect", files={"file": ("notes.docx", b"x")})
    assert bad.status_code == 400 and "unsupported" in bad.json()["detail"]


# ---- a finished run ------------------------------------------------------------------------------------------
def test_status_of_a_finished_run(client, rid):
    st = strict(client.get(f"/api/runs/{rid}/status"))
    assert st["state"] == "finished" and st["done"] and st["signed_off"] and st["error"] is None
    assert [t["id"] for t in st["team"]] == [
        "principal", "auditor", "guard", "features", "models", "explain", "critic", "final", "report",
    ]  # fmt: skip
    status = {t["id"]: t["status"] for t in st["team"]}
    assert status["guard"] == "warning" and status["critic"] == "done"  # the guard blocked a column; the critic signed off
    assert all(v in ("done", "warning") for v in status.values()), status
    assert next(t for t in st["team"] if t["id"] == "guard")["badge"] == "1 blocked"
    assert st["progress"] == {"done": 9, "total": 9, "pct": 100}
    assert st["tokens"] == st["tokens_in"] + st["tokens_out"] > 0 and st["requests"] > 0 and st["elapsed_s"] > 0
    kinds = {e["kind"] for e in st["events"]}
    assert {"llm", "tool", "node", "policy"} <= kinds
    groups = {e["group"] for e in st["events"]}
    assert {"principal", "auditor", "guard", "features", "models", "explain", "critic", "final", "report"} <= groups
    llm = next(e for e in st["events"] if e["kind"] == "llm")
    assert llm["tokens_in"] > 0 and llm["cost_usd"] is not None and llm["model"]
    tools = [e["tool"] for e in st["events"] if e["kind"] == "tool"]
    assert "final_holdout_evaluation" in tools and "threshold_analysis" in tools  # code-run tools are in the feed too
    assert len({e["id"] for e in st["events"]}) == len(st["events"])  # no duplicates


def test_status_cursor_only_returns_new_events(client, rid):
    first = client.get(f"/api/runs/{rid}/status").json()
    again = client.get(f"/api/runs/{rid}/status", params={"cursor": first["cursor"]}).json()
    assert again["events"] == [] and again["cursor"] == first["cursor"]
    half = client.get(f"/api/runs/{rid}/status", params={"cursor": "5.0"}).json()
    assert 0 < len(half["events"]) < len(first["events"]) + 1
    assert client.get(f"/api/runs/{rid}/status", params={"cursor": "garbage"}).status_code == 200


def test_results_document_shape(client, rid):
    res = strict(client.get(f"/api/runs/{rid}/results"))
    assert {"run", "headline", "kpis", "diagnostics", "audit", "models", "pipeline", "report", "tips"} <= set(res)
    assert res["run"]["dataset"]["target"] == "churned" and res["run"]["status"] == "finished"
    k = res["kpis"]
    ch = k["champion"]
    assert ch["family"] and ch["metric"] == "roc_auc" and ch["cv_mean"] is not None and ch["test_score"] is not None
    assert k["leakage"]["n_blocked"] == 1 and k["leakage"]["blocked"][0]["column"] == LEAK
    assert k["leakage"]["blocked"][0]["by"] == "policy" and k["leakage"]["blocked"][0]["screen_score"] > 0.9
    assert k["leakage"]["n_clean"] == k["leakage"]["n_features"] - 1
    assert k["features"]["tested"] is not None and k["features"]["kept"] + k["features"]["rejected"] == k["features"]["tested"]
    c = k["critic"]
    assert c["total"] and c["passed"] <= c["total"] and c["signoff"] and c["brier"] is not None and c["calibration"]
    assert all(t for t in (ch["tip"], k["leakage"]["tip"], k["features"]["tip"], c["tip"]))
    assert LEAK in k["leakage"]["tip"] and "AUC" in ch["tip"]

    d = res["diagnostics"]
    assert d["shap"]["features"] and "direction" in d["shap"]["features"][0] and d["shap"]["tip"]
    assert d["curves"] and d["curves"][0]["values"] and d["curves"][0]["cv_mean"] and d["curves"][0]["recommended_value"] is not None
    assert d["curves"][0]["recommended_score"] is not None and d["curves"][0]["tip"]
    assert d["optuna"]["trials"] and d["critic"]["verdict"] == "signed_off"

    a = res["audit"]
    assert [f["severity"] for f in a["findings"] if f["category"] == "leakage"] == ["high"]
    assert [(x["kind"], x["column"]) for x in a["decisions"]] == [("policy", LEAK)]
    assert a["profile"]["n_rows"] and a["profile"]["columns"] and a["leak_screen"]["rows"][0]["column"] == LEAK

    m = res["models"]
    assert m["rows"] and m["roc"]["figure"] and m["confusion"]["figure"] and m["learning_curve"]["cv_mean"]
    thr = m["threshold"]
    assert len(thr["points"]) == 99 and thr["recommended"]["threshold"] and thr["positive_class"] == "1"
    assert m["calibration"]["bins"] and m["calibration"]["brier"] == c["brier"]
    assert res["report"]["markdown"].startswith("# Data science report") and res["report"]["has_html"]


def test_dashboard_numbers_are_the_tool_outputs_not_recomputed(client, rid, env):
    """Every headline number must equal what the tool wrote to disk."""
    res = client.get(f"/api/runs/{rid}/results").json()
    run_dir = service.runs_root() / rid
    outs = {p.name.rsplit("-", 1)[0]: json.loads(p.read_text(encoding="utf-8"))["output"] for p in sorted((run_dir / "outputs").glob("*.json"))}
    fe, cal, thr = outs["final_holdout_evaluation"], outs["calibration_check"], outs["threshold_analysis"]
    ch = res["kpis"]["champion"]
    assert (ch["cv_mean"], ch["test_score"], ch["test_delta"]) == (fe["cv_mean"], fe["test_score"], fe["delta"])
    assert res["kpis"]["critic"]["brier"] == cal["brier"]
    assert res["models"]["threshold"]["recommended"] == thr["recommended"]
    assert [p["threshold"] for p in res["models"]["threshold"]["points"]] == [p["threshold"] for p in thr["points"]]
    assert res["models"]["threshold"]["points"][49] == thr["points"][49]


def test_threshold_follows_a_recall_target_in_the_goal(env):
    """A recall target in the goal is parsed into goal.constraints at upload; the Model Builder passes it to
    threshold_analysis, and the overview shows the Goal check read from that output."""
    client = env["client"]
    env["brains"].append(PipelineBrain(leak_severity="high", review="none"))
    r = client.post("/api/runs", data={"goal": GOAL + " and keep recall above 70%", "benchmark": "leaky_churn", "profile": "dev"})
    assert r.status_code == 201
    assert service.wait(r.json()["run_id"], 900)
    res = client.get(f"/api/runs/{r.json()['run_id']}/results").json()
    thr = res["models"]["threshold"]
    assert (thr["target_kind"], thr["target_value"], thr["target_source"]) == ("recall", 0.7, "input")
    assert thr["target_met"] is True and thr["recommended"]["recall"] >= 0.7
    gc = res["kpis"]["goal_check"]
    assert gc["all_met"] is True and len(gc["targets"]) == 1
    row = gc["targets"][0]
    assert row["status"] == "met" and row["output_id"].startswith("threshold_analysis-")
    assert row["text"] == f"Recall ≥ 70%: met at threshold {row['threshold']:.2f} (precision {row['precision']:.0%})"
    assert row["reported_in"], "the Model Builder's finding cites the threshold analysis"


def test_generated_pipeline_is_in_results_and_downloadable(client, rid):
    res = client.get(f"/api/runs/{rid}/results").json()
    pipe = res["pipeline"]
    assert pipe["source"] == "run" and pipe["command"] == "python pipeline.py --data leaky_churn.csv"
    ast.parse(pipe["pipeline.py"])
    assert LEAK in pipe["pipeline.py"] and "scikit-learn==" in pipe["requirements.txt"]
    art = client.get(f"/api/runs/{rid}/artifacts/pipeline.py")
    assert art.status_code == 200 and art.text == pipe["pipeline.py"]
    names = [a["name"] for a in client.get(f"/api/runs/{rid}/artifacts").json()]
    assert "pipeline.py" in names and any(n.startswith("shap_bar") for n in names)
    chart = next(n for n in names if n.startswith("shap_bar") and n.endswith(".json"))
    assert client.get(f"/api/runs/{rid}/artifacts/{chart}").status_code == 200


def test_pipeline_is_generated_on_demand_for_older_runs(client, rid, env):
    """A run from before the export tool has no export/ folder; the code is rebuilt from the saved state."""
    src = service.runs_root() / rid
    copy_id = rid + "-old"
    shutil.copytree(src, service.runs_root() / copy_id, ignore=shutil.ignore_patterns("export"))
    old = client.get(f"/api/runs/{copy_id}/results").json()["pipeline"]
    new = client.get(f"/api/runs/{rid}/results").json()["pipeline"]
    assert old["source"].startswith("generated") and new["source"] == "run"
    assert old["pipeline.py"].replace(copy_id, rid) == new["pipeline.py"]
    assert old["requirements.txt"] == new["requirements.txt"]
    assert not (service.runs_root() / copy_id / "export").exists()  # a GET never writes


def test_bundle_zip_contents(client, rid):
    r = client.get(f"/api/runs/{rid}/bundle.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(z.namelist()) == [
        "model_validation.html", "model_validation.md", "pipeline.py", "report.html", "report.md",
        "requirements.txt", "state.json",
    ]  # fmt: skip
    assert json.loads(z.read("state.json"))["run_id"] == rid
    assert b"Executive summary" in z.read("report.md") and b"<html" in z.read("report.html").lower()[:2000]
    ast.parse(z.read("pipeline.py").decode("utf-8"))
    assert z.testzip() is None


def test_report_endpoints(client, rid):
    html = client.get(f"/api/runs/{rid}/report")
    assert html.status_code == 200 and "text/html" in html.headers["content-type"]
    md = client.get(f"/api/runs/{rid}/report", params={"format": "md"})
    assert md.status_code == 200 and md.text.startswith("# Data science report")


def test_validation_document_endpoint(client, rid):
    html = client.get(f"/api/runs/{rid}/validation")
    assert html.status_code == 200 and "text/html" in html.headers["content-type"]
    md = client.get(f"/api/runs/{rid}/validation", params={"format": "md"})
    assert md.status_code == 200 and md.text.startswith("# Model validation document")
    assert client.get("/api/runs/nope/validation").status_code == 404


def test_playbooks_endpoint_lists_all_and_explains_a_run(client, rid):
    plain = strict(client.get("/api/playbooks"))
    assert plain["run"] is None and {"imbalanced_data", "small_data"} <= {b["name"] for b in plain["playbooks"]}
    assert all(b["trigger"] and b["body"] and b["applies_to"] for b in plain["playbooks"])
    assert {"principal", "critic", "chat"} <= {a["name"] for a in plain["agents"]}
    run = strict(client.get("/api/playbooks", params={"run_id": rid}))["run"]
    assert run["run_key"] == rid and run["goal"] == GOAL
    assert all(p["reasons"] and p["trigger"] and p["agent"] for p in run["loaded"] if p["via"] == "trigger")
    assert client.get("/api/playbooks", params={"run_id": "nope"}).status_code >= 400


def test_past_runs_listing_and_eval_run_keys(client, rid, env):
    rows = client.get("/api/runs").json()["runs"]
    row = next(r for r in rows if r["run_id"] == rid)
    assert row["api_id"] == rid and row["state"] == "finished" and row["target"] == "churned" and row["has_report"]
    dst = service.evals_root() / "e1" / "runs" / rid
    if not dst.exists():
        shutil.copytree(service.runs_root() / rid, dst)
    key = f"eval:e1~{rid}"  # a slash inside a URL path is written ~
    assert client.get(f"/api/runs/{key}/status").status_code == 200
    assert client.get(f"/api/runs/{key}/results").json()["run"]["run_key"] == f"eval:e1/{rid}"
    assert any(r["api_id"] == key for r in client.get("/api/runs").json()["runs"])
    assert all(r["source"] == "runs" for r in client.get("/api/runs", params={"include_evals": "false"}).json()["runs"])


# ---- 404s ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "/api/runs/nope/status",
        "/api/runs/nope/results",
        "/api/runs/nope/report",
        "/api/runs/nope/bundle.zip",
        "/api/runs/nope/artifacts",
        "/api/runs/nope/artifacts/pipeline.py",
        "/api/runs/eval:zzz~nope/status",
        "/api/evals/nope",
    ],
)
def test_unknown_things_are_404(client, path):
    r = client.get(path)
    assert r.status_code == 404, (path, r.text)
    assert "detail" in r.json()


def test_missing_artifact_and_traversal_are_404(client, rid):
    assert client.get(f"/api/runs/{rid}/artifacts/nothing.html").status_code == 404
    for name in ("..", ".env", "..%2Fstate.json", "%2e%2e%2fstate.json"):
        assert client.get(f"/api/runs/{rid}/artifacts/{name}").status_code in (404, 400), name


# ---- evals ---------------------------------------------------------------------------------------------------
def test_evals_list_detail_and_compare(client, env):
    def card(eid, rate, cost):
        d = service.evals_root() / eid
        (d / "runs").mkdir(parents=True, exist_ok=True)
        (d / "scorecard.json").write_text(
            json.dumps({
                "eval_id": eid, "n_runs": 4, "total_cost_usd": 0.1, "profiles": {"claude_dev": {"n_runs": 4, "detection_recall": rate, "cost_usd_per_run": cost, "tool_error_rate": 0.1}},
                "headline": {"profile": "claude_dev", "lines": [f"line of {eid}"]},
            }),
            encoding="utf-8",
        )  # fmt: skip

    card("p1", 0.5, 0.03)
    card("p2", 1.0, 0.02)
    listed = {e["eval_id"]: e for e in client.get("/api/evals").json()}
    assert listed["p1"]["headline"] == ["line of p1"]
    assert client.get("/api/evals/p2").json()["profiles"]["claude_dev"]["detection_recall"] == 1.0
    cmp = client.get("/api/evals/compare", params={"a": "p1", "b": "p2"}).json()
    row = {r["key"]: r for r in cmp["rows"]}
    assert cmp["profile"] == "claude_dev" and (row["detection_recall"]["a"], row["detection_recall"]["b"]) == (0.5, 1.0)
    assert row["detection_recall"]["better"] == "b" and row["cost_usd_per_run"]["better"] == "b"  # lower cost is better
    assert row["decision_accuracy"]["a"] is None and row["decision_accuracy"]["better"] is None  # missing stays missing
    assert client.get("/api/evals/compare", params={"a": "p1", "b": "nope"}).status_code == 404
    assert client.get("/api/evals/compare", params={"a": "p1", "b": "p2", "profile": "zzz"}).status_code == 400


# ---- a run in progress (own run: gated) -----------------------------------------------------------------------
def test_live_status_while_running_and_one_run_at_a_time(client, env):
    brain = Gated(leak_severity="high", review="none")
    env["brains"].append(brain)
    r = client.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev"})
    assert r.status_code == 201
    rid = r.json()["run_id"]
    try:
        assert brain.entered.wait(60)
        st = strict(client.get(f"/api/runs/{rid}/status"))
        assert st["state"] == "running" and not st["done"] and st["current"] == {"id": "principal", "label": "Principal"}
        assert st["team"][0]["status"] == "running" and all(t["status"] == "pending" for t in st["team"][1:])
        assert st["progress"]["pct"] == 0 and st["events"][0]["text"].startswith("Principal")
        # a second run is refused while one is going
        again = client.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev"})
        assert again.status_code == 409
        assert client.get("/api/runs").json()["active_run"] == rid
        # results of a run that has barely started are readable and mostly empty (the page shows dashes)
        res = strict(client.get(f"/api/runs/{rid}/results"))
        assert res["kpis"]["champion"]["family"] is None and res["kpis"]["leakage"]["n_blocked"] is None
        assert res["kpis"]["critic"]["total"] is None and res["pipeline"] is None and res["models"]["threshold"] is None
    finally:
        brain.gate.set()
    assert service.wait(rid, 900)
    assert strict(client.get(f"/api/runs/{rid}/status"))["state"] == "finished"


# ---- the frontend -------------------------------------------------------------------------------------------
def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DS Agent Workbench" in r.text
    for asset in ("/app.js", "/styles.css", "/vendor/plotly.min.js"):
        assert client.get(asset).status_code == 200, asset
    assert client.get("/api/health").json()["ok"] is True


# ---- Phase 5c polish -----------------------------------------------------------------------------------------
def test_dashboard_runs_are_fresh_no_llm_cache(monkeypatch, env):
    """Runs started from the dashboard turn the LLM response cache off; tests/evals can still pass their own."""
    seen = {}

    def fake_start(path, goal, **kw):
        seen.update(kw)
        return "20990101-000000-abcdef"

    monkeypatch.setattr(service, "start_run", fake_start)
    app = TestClient(create_app(web_dir=WEB))
    r = app.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev"})
    assert r.status_code == 201 and seen["enable_cache"] is False
    app2 = TestClient(create_app(start_kwargs=lambda: {"enable_cache": True}, web_dir=WEB))
    app2.post("/api/runs", data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev"})
    assert seen["enable_cache"] is True


def test_run_header_flags_cache_and_runs_carry_a_utc_iso_time(client, rid):
    res = client.get(f"/api/runs/{rid}/results").json()
    assert res["run"]["llm_cache"] is False  # a fake-LLM run never reads the cache
    assert res["run"]["task_type"] == "binary" and res["run"]["created_at"]
    row = next(r for r in client.get("/api/runs").json()["runs"] if r["api_id"] == rid)
    assert row["created_iso"].endswith("+00:00") and row["created_iso"][:10] == row["created"][:10]


def test_display_names_say_logistic_regression_for_a_linear_classifier(client, rid):
    res = client.get(f"/api/runs/{rid}/results").json()
    labels = {r["family"]: r["label"] for r in res["models"]["rows"]}
    if "linear" in labels:
        assert labels["linear"] == "Logistic regression"
    assert "linear" not in (res["models"]["selection_reason"] or "").split()
    from dsagent.api.plain import family_plain
    from dsagent.core.display import family_label, name_families

    assert family_label("linear", "regression") == "Linear regression"
    assert family_label("linear", "binary") == "Logistic regression"
    assert family_plain("linear", "multiclass").startswith("logistic regression")
    assert name_families("Selected: linear; linear has the best CV roc_auc.", "binary") == (
        "Selected: Logistic regression; Logistic regression has the best CV roc_auc."
    )
    assert name_families("a linear relationship", "binary") == "a linear relationship"


def test_bookkeeping_findings_are_technical_notes():
    from dsagent.api.views import is_technical_note

    plan_note = {
        "severity": "low", "title": "Non-critical number-format failure in plan rationale",
        "detail": "The number check flagged a bare target figure written in step s5 rationale prose.",
        "evidence": [{"output_id": "verify_numbers-040", "field": "checks[id=plan_text_clean].detail"}],
    }  # fmt: skip
    data_note = {
        "severity": "low", "title": "Target classes are imbalanced", "detail": "Churned is the minority class.",
        "evidence": [{"output_id": "target_distribution-004", "field": "minority_share"}],
    }  # fmt: skip
    assert is_technical_note(plan_note) and not is_technical_note(data_note)
    assert not is_technical_note({**plan_note, "severity": "critical"})  # never hide a critical one


def test_feature_tip_when_nothing_is_kept():
    from dsagent.api.plain import features_tip

    assert "no new idea beat the plain features" in features_tip(2, 0, None, "roc_auc")


def test_confusion_matrix_puts_counts_and_shares_on_separate_lines(client, rid):
    res = client.get(f"/api/runs/{rid}/results").json()
    cm = res["models"]["confusion"]["figure"]
    cell = cm["data"][0]["text"][0][0]
    count, share = cell.split("<br>")
    assert count.startswith("<b>") and share.endswith("of true")


# ---- the saved model and scoring new data (Phase 6) ----------------------------------------------------------
def test_finished_run_saved_a_model_card(client, rid):
    card = strict(client.get(f"/api/runs/{rid}/model"))
    assert card["target"] == "churned" and card["task_type"] == "binary"
    assert card["test_score"] is not None and card["threshold"] is not None
    assert LEAK in {e["column"] for e in card["excluded"]}  # the policy exclusion is recorded with its reason
    assert LEAK not in {f["name"] for f in card["features"]}


def test_predict_scores_rows_and_offers_a_download(client, rid, env):
    import polars as pl

    rows = pl.read_csv(env["bench"] / "leaky_churn.csv").head(12).drop("churned")
    buf = io.BytesIO()
    rows.write_csv(buf)
    r = client.post(f"/api/runs/{rid}/predict", files={"file": ("new.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 200, r.text
    doc = strict(r)
    assert doc["n_rows"] == 12 and len(doc["rows"]) == 12 and doc["n_explained"] == 12
    first = doc["rows"][0]
    assert first["prediction"] in ("0", "1") and first["decision"] in ("0", "1")
    assert 0 <= first["probability"] <= 1 and len(first["reasons"]) == 3
    assert all(x["column"] != LEAK for row in doc["rows"] for x in row["reasons"])
    csv = client.get(doc["download_url"])
    assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
    header = csv.text.splitlines()[0]
    assert "prediction" in header and "decision" in header and "reason_1" in header


def test_predict_rejects_a_file_with_missing_or_wrong_columns(client, rid, env):
    import polars as pl

    rows = pl.read_csv(env["bench"] / "leaky_churn.csv").head(5).drop(["churned", "contract"])
    rows = rows.with_columns(pl.lit("many").alias("support_calls"))
    buf = io.BytesIO()
    rows.write_csv(buf)
    r = client.post(f"/api/runs/{rid}/predict", files={"file": ("bad.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 422
    problems = r.json()["detail"]["problems"]
    assert "missing column 'contract'" in problems
    assert any("'support_calls' should hold numbers" in p for p in problems)


def test_predict_download_refuses_path_tricks(client, rid):
    assert client.get(f"/api/runs/{rid}/predictions/..%2Fstate.json").status_code in (400, 404)
    assert client.get(f"/api/runs/{rid}/predictions/nope_scored.csv").status_code == 404


# ---- human review of the decisions (Phase 6) -------------------------------------------------------------------
def test_review_decisions_pauses_then_resumes_through_the_api(env):
    brains = env["brains"]
    brains.append(PipelineBrain(leak_severity="high", review="none"))
    client = TestClient(
        create_app(
            start_kwargs=lambda: {"llm": make_llm(brains.pop(0), "api"), "limits": small_limits()},
            review_kwargs=lambda: {"llm": make_llm(PipelineBrain(leak_severity="high", review="none"), "api")},
            web_dir=WEB,
        )
    )
    r = client.post(
        "/api/runs",
        data={"goal": GOAL, "benchmark": "leaky_churn", "profile": "dev", "review_decisions": "true"},
    )
    assert r.status_code == 201, r.text
    rid = r.json()["run_id"]
    assert service.wait(rid, 900)
    st = strict(client.get(f"/api/runs/{rid}/status"))
    assert st["state"] == "awaiting_review"
    assert not st["team"] or all(t["status"] != "skipped" for t in st["team"] if t["id"] in ("models", "critic"))
    rv = strict(client.get(f"/api/runs/{rid}/review"))
    assert rv["pending"] and rv["review_decisions"]
    pol = next(i for i in rv["items"] if i["kind"] == "policy_exclusion" and i["column"] == LEAK)
    # overriding the policy exclusion without a reason is refused, and the run stays paused
    bad = client.post(f"/api/runs/{rid}/review", json={"actions": [{"decision_id": pol["decision_id"], "action": "override"}]})
    assert bad.status_code == 422 and "needs a typed reason" in bad.json()["detail"]["problems"][0]
    assert strict(client.get(f"/api/runs/{rid}/status"))["state"] == "awaiting_review"
    ok = client.post(f"/api/runs/{rid}/review", json={"actions": [{"decision_id": pol["decision_id"], "action": "approve"}]})
    assert ok.status_code == 202, ok.text
    assert service.wait(rid, 900)
    assert strict(client.get(f"/api/runs/{rid}/status"))["state"] == "finished"
    res = strict(client.get(f"/api/runs/{rid}/results"))
    assert LEAK in {b["column"] for b in res["kpis"]["leakage"]["blocked"]}
    assert strict(client.get(f"/api/runs/{rid}/review"))["answered"]["actions"][0]["action"] == "approve"
    # answering twice is refused
    assert client.post(f"/api/runs/{rid}/review", json={"actions": []}).status_code == 400
