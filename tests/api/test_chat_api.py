"""The chat endpoints and clustering over HTTP. Scripted fake LLM; no network."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dsagent import service
from dsagent.api.app import create_app
from tests.agents.cluster_data import ClusterBrain, blobs_csv
from tests.agents.conftest import Script, make_llm, reply
from tests.agents.test_graph_e2e import small_limits


@pytest.fixture
def served(tmp_path, monkeypatch):
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "x")
    monkeypatch.setattr(service, "_CFG", service._Config(runs_root=tmp_path / "runs"))
    brain, chat_script = ClusterBrain(), Script()
    app = create_app(
        start_kwargs=lambda: {"llm": make_llm(brain, "api"), "limits": small_limits()},
        chat_kwargs=lambda: {
            "llm": make_llm(chat_script, "chat"),
            "run_kwargs": {"llm": make_llm(brain, "api"), "limits": small_limits()},
        },
    )
    return TestClient(app), chat_script, blobs_csv(tmp_path / "shoppers.csv")


def test_chat_is_disabled_for_autopilot_with_one_line(served):
    client, _, _ = served
    view = client.get("/api/chat", params={"profile": "autopilot"}).json()
    assert view["enabled"] is False and "Autopilot" in view["reason"] and "\n" not in view["reason"]
    r = client.post("/api/chat", data={"message": "hi", "profile": "autopilot"})
    assert r.status_code == 400 and "Autopilot" in r.json()["detail"]


def test_chat_starts_a_clustering_run_and_the_conversation_follows_it(served):
    client, script, data = served
    script.queue += [
        reply(("start_run", {"task": "clustering"})),
        reply(("submit_reply", {"kind": "plan", "text": "Grouping your customers into segments."})),
    ]
    with data.open("rb") as fh:
        r = client.post(
            "/api/chat", data={"message": "group my customers into segments", "profile": "dev"},
            files={"file": ("shoppers.csv", fh)},
        )  # fmt: skip
    assert r.status_code == 200, r.text
    rid = r.json()["started_run"]
    assert rid and r.json()["session"].startswith("sess-")
    assert service.wait(rid, 240)
    view = client.get("/api/chat", params={"run_id": rid}).json()
    assert view["enabled"] and [m["role"] for m in view["messages"]] == ["user", "assistant"]
    doc = client.get(f"/api/runs/{rid}/results").json()
    cl = doc["clustering"]
    assert doc["run"]["task_type"] == "clustering" and cl["k"] == 3 and len(cl["segments"]) == 3
    assert all("{{" not in s["description"] for s in cl["segments"])
    assert cl["k_figure"] and cl["scatter_figure"] and cl["heatmap_figure"]
    assert cl["columns_used"] and "customer_id" not in cl["columns_used"]
    team = [t["id"] for t in client.get(f"/api/runs/{rid}/status").json()["team"]]
    assert "features" not in team and "final" not in team


def test_inspect_offers_no_target_and_unknown_sessions_are_404(served):
    client, _, data = served
    with data.open("rb") as fh:
        info = client.post("/api/datasets/inspect", files={"file": ("s.csv", fh)}).json()
    assert any(g.get("task") == "clustering" and g["target"] is None for g in info["example_goals"])
    assert client.get("/api/chat", params={"session": "../x"}).status_code == 404
