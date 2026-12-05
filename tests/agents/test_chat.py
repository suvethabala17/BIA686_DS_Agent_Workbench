"""The Chat agent: grounded replies, clarifying questions, confirmation before a run, guardrails, and what-if
child runs. Scripted fake LLM; the parent run is made once by the no-LLM recipe."""

from __future__ import annotations

import json
import shutil

import pytest

from dsagent.agents import chat
from dsagent.agents.graph import make_llm as make_profile_llm
from dsagent.agents.graph import run_agents
from dsagent.agents.whatif import run_what_if
from dsagent.core.paths import RunPaths
from dsagent.core.state import load_state, save_state
from dsagent.tools.chat import WhatIfChange, what_if_problems
from tests.agents.conftest import Script, last_tool_json, make_llm, offered_tools, reply
from tests.agents.test_graph_e2e import small_limits

LEAK = "churn_risk_score"


def say(kind: str, text: str):
    return reply(("submit_reply", {"kind": kind, "text": text}))


@pytest.fixture(scope="module")
def parent_root(bench_dir, tmp_path_factory):
    """A finished run on the leaky churn benchmark, marked as an AI run (the chat is off for Autopilot)."""
    root = tmp_path_factory.mktemp("chat-parent")
    run_agents(
        bench_dir / "leaky_churn.csv", "predict which customers churn", target="churned", profile="autopilot",
        runs_root=root, run_id="p", limits=small_limits(),
    )  # fmt: skip
    state = load_state("p", root)
    state.mode = "agents"
    save_state(state, root)
    return root


@pytest.fixture
def runs(parent_root, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(parent_root / "p", root / "p")
    return root


class Backend:
    def __init__(self) -> None:
        self.runs: list[dict] = []
        self.what_ifs: list[tuple[str, WhatIfChange]] = []

    def start_run(self, **kw) -> str:
        self.runs.append(kw)
        return "new-run"

    def start_what_if(self, parent_run_id, change) -> str:
        self.what_ifs.append((parent_run_id, change))
        return "child-run"


def turn(root, script, message, **kw):
    kw.setdefault("run_id", "p")
    home = kw.pop("home", root / "p")
    return chat.chat_turn(home, message, llm=make_llm(script, "p"), runs_root=root, **kw)


def facts(kw) -> dict[str, str]:
    lines = kw["messages"][1]["content"].splitlines()
    return {s[2:].split(": {{ref:")[0]: "{{ref:" + s.split("{{ref:")[1].split("}}")[0] + "}}" for s in lines
            if s.startswith("- ") and "{{ref:" in s}  # fmt: skip


# ---- grounding -------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    ["The held-out score is 0.71.", "The score is {{ref:leaderboard-999.dummy_mean}}.",
     "The score is {{ref:compare_runs-9999.a_score}}.", "I used compare_runs for this."],
    ids=["bare-number", "unknown-output", "unknown-chat-output", "tool-name"],
)  # fmt: skip
def test_an_ungrounded_reply_is_rejected_then_corrected(keys, runs, bad):
    def good(kw):
        assert "was rejected" in kw["messages"][-1]["content"]
        return say("answer", f"The held-out score is {facts(script.requests[0])['held-out test score']}.")

    script = Script(say("answer", bad), good)
    out = turn(runs, script, "how good is it?")
    assert out.kind == "answer"
    ref = next(p for p in out.parts if p["type"] == "ref")
    state = load_state("p", runs)
    stored = json.loads((RunPaths.for_run("p", runs).outputs_dir / f"{ref['output_id']}.json").read_text())
    assert ref["tool"] == "final_holdout_evaluation" and float(ref["value"]) == pytest.approx(
        stored["output"]["test_score"], abs=0.01
    )
    assert state.run_id == "p" and [m.role for m in chat.history(runs / "p")] == ["user", "assistant"]


def test_a_reply_that_never_gets_grounded_is_not_shown(keys, runs):
    out = turn(runs, Script(*[say("answer", "It is 99 percent accurate.")] * 6), "how good is it?")
    assert out.kind == "error" and "99" not in out.text


def test_the_prompt_holds_facts_but_no_rows(keys, runs):
    script = Script(say("cannot", "I do not have that. I can run a what-if if it helps."))
    turn(runs, script, "what is the weather?")
    prompt = json.dumps(script.requests[0]["messages"])
    assert "held-out test score" in prompt and "C100000" not in prompt and len(prompt) < 14_000


# ---- before a run ----------------------------------------------------------------------------------------
def test_ambiguous_target_is_asked_about_then_confirmed(keys, bench_dir, tmp_path):
    backend, home = Backend(), tmp_path / "session"
    data = bench_dir / "leaky_churn.csv"

    def blocked(kw):
        assert "has not confirmed the target" in kw["messages"][-1]["content"]
        return say("question", "Is 'churned' the column you want to predict?")

    first = Script(reply(("start_run", {"task": "prediction", "target": "churned"})), blocked)
    out = turn(
        tmp_path, first, "tell me who will leave", run_id=None, home=home, data_path=data, backend=backend
    )
    assert out.kind == "question" and backend.runs == []
    assert "start_run" in offered_tools(first.requests[0]) and "what_if" not in offered_tools(
        first.requests[0]
    )

    second = Script(
        reply(("start_run", {"task": "prediction", "target": "churned"})),
        say("plan", "Starting a run that predicts churned."),
    )
    out = turn(tmp_path, second, "Yes", run_id=None, home=home, data_path=data, backend=backend)
    assert out.kind == "plan" and out.actions[0]["type"] == "run_started"
    assert backend.runs == [
        {
            "goal": "tell me who will leave (predict churned)",
            "target": "churned",
            "task": "prediction",
            "metric": None,
        }
    ]
    assert len(chat.history(home)) == 4


def test_no_third_clarifying_question(keys, bench_dir, tmp_path):
    home, data = tmp_path / "s", bench_dir / "leaky_churn.csv"
    for _ in range(chat.MAX_QUESTIONS):
        turn(tmp_path, Script(say("question", "Which column?")), "hm", run_id=None, home=home, data_path=data)
    script = Script(say("question", "Which column?"), say("cannot", "Please name the column to predict."))
    out = turn(tmp_path, script, "hm", run_id=None, home=home, data_path=data)
    assert out.kind == "cannot"


def test_clustering_is_started_only_when_asked_for(keys, bench_dir, tmp_path):
    backend, data = Backend(), bench_dir / "segments_four.csv"
    script = Script(
        reply(("start_run", {"task": "clustering"})), say("plan", "Grouping your customers into segments.")
    )
    turn(tmp_path, script, "group my customers into segments", run_id=None, home=tmp_path / "a", data_path=data,
         backend=backend)  # fmt: skip
    assert backend.runs[0]["task"] == "clustering" and backend.runs[0]["target"] is None
    script = Script(reply(("start_run", {"task": "clustering"})), say("question", "Should I group the rows?"))
    turn(tmp_path, script, "look at this", run_id=None, home=tmp_path / "b", data_path=data, backend=backend)
    assert len(backend.runs) == 1


def test_autopilot_has_no_chat(keys, runs):
    with pytest.raises(chat.ChatDisabled, match="Autopilot"):
        chat.chat_turn(runs / "p", "hi", llm=make_profile_llm("autopilot"), runs_root=runs, run_id="p")
    state = load_state("p", runs)
    state.mode = "autopilot"
    save_state(state, runs)
    with pytest.raises(chat.ChatDisabled):
        turn(runs, Script(), "hi")


# ---- what-if and guardrails ------------------------------------------------------------------------------
def test_chat_cannot_bring_back_a_policy_exclusion(keys, runs):
    state = load_state("p", runs)
    assert LEAK in state.policy_excluded_columns()
    assert any("review" in p for p in what_if_problems(state, WhatIfChange(add_columns=[LEAK])))
    backend = Backend()

    def refused(kw):
        assert "cannot bring it back" in kw["messages"][-1]["content"]
        return say("cannot", f"I cannot add {LEAK} back here; use the review step with a written reason.")

    out = turn(
        runs, Script(reply(("what_if", {"add_columns": [LEAK]})), refused), "add it back", backend=backend
    )
    assert out.kind == "cannot" and backend.what_ifs == []
    with pytest.raises(ValueError, match="cannot bring it back"):
        run_what_if("p", WhatIfChange(add_columns=[LEAK]), runs_root=runs, run_id="nope")


def test_what_if_is_a_new_child_run_and_the_parent_is_untouched(keys, runs):
    parent_dir = runs / "p"
    before = (parent_dir / "state.json").read_bytes()
    files = sorted(p.relative_to(parent_dir) for p in parent_dir.rglob("*"))
    backend = Backend()
    script = Script(
        reply(("what_if", {"drop_columns": ["region"]})), say("plan", "Re-running without region.")
    )
    out = turn(runs, script, "what happens without region?", backend=backend)
    assert out.actions == [{"type": "what_if_started", "run_id": "child-run", "parent_run_id": "p"}]
    assert backend.what_ifs[0][1].drop_columns == ["region"]

    child = run_what_if("p", backend.what_ifs[0][1], runs_root=runs, run_id="c")
    assert (
        child.parent_run_id == "p"
        and child.whatif == "without region"
        and "region" in child.excluded_columns()
    )
    assert LEAK in child.excluded_columns() and child.experiments
    assert not RunPaths.for_run("c", runs).test_parquet.exists() and child.dataset.split.final_eval_done
    assert not any(r.tool == "final_holdout_evaluation" for r in child.tool_calls)
    assert (parent_dir / "state.json").read_bytes() == before
    chat_files = {"chat.jsonl", "chat"}
    after = sorted(
        p.relative_to(parent_dir)
        for p in parent_dir.rglob("*")
        if p.relative_to(parent_dir).parts[0] not in chat_files
    )
    assert after == [f for f in files if f.parts[0] not in chat_files]

    def compared(kw):
        oid = last_tool_json(kw)["output_id"]
        return say(
            "answer",
            f"Score before {{{{ref:{oid}.a_score|round2}}}}, after {{{{ref:{oid}.b_same_model_score|round2}}}}.",
        )

    out = turn(runs, Script(reply(("compare_runs", {})), compared), "compare them")
    assert out.kind == "answer" and sum(p["type"] == "ref" for p in out.parts) == 2


def test_a_threshold_what_if_reports_that_threshold(runs):
    child = run_what_if("p", WhatIfChange(threshold=0.4), runs_root=runs, run_id="t")
    call = next(r for r in child.tool_calls if r.tool == "threshold_analysis")
    doc = json.loads((RunPaths.for_run("t", runs).outputs_dir / f"{call.output_id}.json").read_text())
    assert doc["output"]["chosen_point"]["threshold"] == pytest.approx(0.4)
