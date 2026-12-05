"""The first-time experience through the API (TestClient): the welcome page, inspecting an upload (preview,
example goals, friendly edge cases) and a whole Autopilot run with no API key and no network."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsagent import service
from dsagent.api.app import create_app
from tests.agents.test_graph_e2e import small_limits

WEB = Path(__file__).resolve().parents[2] / "ui" / "web"
KEYS = ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY")


@pytest.fixture(scope="module")
def client(tmp_path_factory, bench_dir):
    mp = pytest.MonkeyPatch()
    for k in KEYS:
        mp.delenv(k, raising=False)
    mp.setattr(service, "_load_env", lambda: None)  # a developer's .env must not give this test a key
    tmp = tmp_path_factory.mktemp("first")
    before = (service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir)
    service.configure(runs_root=tmp / "runs", evals_root=tmp / "evals", data_dir=bench_dir)
    yield TestClient(create_app(start_kwargs=lambda: {"limits": small_limits()}, web_dir=WEB))
    service._CFG.runs_root, service._CFG.evals_root, service._CFG.data_dir = before
    mp.undo()


def upload(client, name: str, data: bytes):
    return client.post("/api/datasets/inspect", files={"file": (name, data, "text/csv")})


def test_the_page_starts_on_a_welcome_screen(client):
    page = client.get("/").text
    for piece in ('id="welcome"', 'id="setup"', 'id="simple"', 'id="pastBtn"', 'src="flow.js"'):
        assert piece in page, piece
    assert 'id="goalInput"' not in page  # the goal box is a step of the guided setup, not always on screen
    flow, app = client.get("/flow.js").text, client.get("/app.js").text
    for words in ("Upload your data", "try a sample dataset", "Autopilot", "AI agents", "Checking your data"):
        assert words in flow, words
    assert "S.runs.find(r => r.state === \"finished\"" not in app  # a past run is never opened on its own
    assert 'localStorage.getItem("plain") !== "0"' in app  # plain English is on for a first visit


def test_nothing_is_preloaded_for_a_new_user(client):
    runs = client.get("/api/runs?include_evals=false").json()
    assert runs["runs"] == [] and runs["active_run"] is None


def test_autopilot_is_offered_first_and_needs_no_key(client, monkeypatch):
    client.get("/api/profiles")  # a first call imports the LLM library, which may read a developer's .env
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    profs = client.get("/api/profiles").json()
    assert profs[0]["name"] == "autopilot" and profs[0]["key_set"] and profs[0]["key_env"] is None
    assert not any(p["key_set"] for p in profs if p["name"] in ("claude_dev", "claude", "backup", "dev"))


def test_inspect_gives_a_preview_and_example_goals(client, bench_dir):
    info = upload(client, "churn.csv", (bench_dir / "leaky_churn.csv").read_bytes()).json()
    assert info["problems"] == [] and 0 < len(info["preview"]) <= 8
    assert len(info["preview"][0]) == info["n_columns"]
    *predict, segment = info["example_goals"]
    assert len(predict) == 3
    assert all(g["target"] == "churned" and "churned" in g["text"] for g in predict)
    assert segment["task"] == "clustering" and segment["target"] is None


@pytest.mark.parametrize(
    ("name", "data", "words"),
    [
        ("tiny.csv", b"a,b\n1,0\n2,1\n3,0\n", "only 3 rows"),
        ("one.csv", ("a\n" + "\n".join(str(i % 7) for i in range(200))).encode(), "only one column"),
        ("header.csv", b"a,b,c\n", "no rows"),
        (
            "ids.csv",
            ("id,flag\n" + "\n".join(f"CUST-{i:06d},yes" for i in range(200))).encode(),
            "No column can be predicted",
        ),
    ],
)
def test_unusable_data_gets_a_plain_message(client, name, data, words):
    r = upload(client, name, data)
    assert r.status_code == 200, r.text
    assert words in " ".join(r.json()["problems"])


@pytest.mark.parametrize(
    ("name", "data", "words"),
    [
        ("empty.csv", b"", "empty"),
        ("notes.docx", b"x", "unsupported file type"),
        ("broken.parquet", b"not a parquet file", "could not read"),
    ],
)
def test_bad_files_are_refused_with_a_reason(client, name, data, words):
    r = upload(client, name, data)
    assert r.status_code == 400 and words in r.json()["detail"]


def test_unusable_columns_are_marked(client):
    rows = "\n".join(f"CUST-{i:06d},{i % 13},only,{i % 2}" for i in range(200))
    info = upload(client, "mix.csv", f"customer_id,age,country,bought\n{rows}".encode()).json()
    assert info["problems"] == []
    assert set(info["unusable_targets"]) == {"customer_id", "country"}
    assert info["suggested_targets"][0]["column"] == "bought"


def test_welcome_to_results_with_autopilot_and_no_key(client):
    info = client.post("/api/datasets/inspect", data={"benchmark": "leaky_churn"}).json()
    r = client.post(
        "/api/runs",
        data={
            "goal": info["example_goals"][0]["text"],
            "target": info["suggested_target"],
            "benchmark": "leaky_churn",
            "profile": "autopilot",
        },
    )
    assert r.status_code == 201, r.text
    rid = r.json()["run_id"]
    assert service.wait(rid, 600)
    st = client.get(f"/api/runs/{rid}/status").json()
    assert st["state"] == "finished" and st["requests"] == 0 and st["cost_usd"] == 0
    doc = client.get(f"/api/runs/{rid}/results").json()
    assert doc["run"]["mode"] == "autopilot"
    assert doc["executive_summary"] and "{{" not in doc["executive_summary"]
    assert doc["diagnostics"]["shap"]["features"]
    kd = {d["column"]: d["reason"] for d in doc["key_decisions"]}
    assert "predicts churned almost perfectly" in kd["churn_risk_score"]
    report = client.get(f"/api/runs/{rid}/report")
    assert report.status_code == 200 and "Autopilot" in report.text
    scored = client.post(
        f"/api/runs/{rid}/predict",
        files={"file": ("new.csv", Path(service.list_benchmarks()[0].path).read_bytes()[:2000], "text/csv")},
    )
    assert scored.status_code in (200, 422), scored.text


def test_comparison_endpoint_is_empty_until_built(client):
    assert client.get("/api/evals/autopilot-vs-agents").json() == {}
