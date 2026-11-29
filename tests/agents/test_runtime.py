"""Agent runtime: allowlist, argument validation, guards, trace. All with a scripted fake LLM."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from dsagent.agents.runtime import AgentSpec, Submission, compact_result, tool_schema
from dsagent.agents.tracing import read_trace
from dsagent.core.paths import RunPaths
from dsagent.core.state import save_state
from tests.agents.conftest import Script, offered_tools, reply, tool_messages

AGENT = "data_auditor"
SPEC = AgentSpec(AGENT, ("duplicates", "profile_dataset", "target_distribution"), "You are a test agent.")


class Answer(BaseModel):
    text: str = Field(max_length=20)


SUB = Submission("submit_answer", Answer, "Final answer.")


def run(make_runtime, *replies, spec=SPEC, sub=SUB, tools=None, limits=None):
    script = Script(*replies)
    runtime, ctx, state, llm = make_runtime(script)
    if limits:
        state.limits = state.limits.model_copy(
            update={"agents": state.limits.agents.model_copy(update=limits)}
        )
    res = runtime.run_turn(spec, step="s1", task="do it", ctx=ctx, submission=sub, tools=tools)
    return res, script, state, runtime


# ---- schemas -------------------------------------------------------------------------------------------
def test_tool_schemas_are_generated_from_the_pydantic_input_models():
    s = tool_schema("profile_dataset")["function"]
    props = s["parameters"]["properties"]
    assert s["name"] == "profile_dataset" and props["top_k"]["type"] == "integer"
    assert (props["top_k"]["minimum"], props["top_k"]["maximum"]) == (1, 20)
    assert props["columns"]["type"] == "array"  # `list[str] | None` is flattened to the array
    assert "required" not in s["parameters"]  # every field optional here
    assert "title" not in json.dumps(s)  # compacted to save prompt tokens
    required = tool_schema("list_metrics_for_task")["function"]["parameters"]
    assert required["required"] == ["task_type"]
    assert set(required["properties"]["task_type"]["enum"]) == {"binary", "multiclass", "regression"}


def test_compact_result_is_short_and_has_no_figures(train_ctx):
    from dsagent.tools import charts as C
    from dsagent.tools import quality as Q

    out = Q.duplicates(train_ctx, Q.DuplicatesInput())
    text = compact_result(out)
    assert "summary" in text and len(text) < 2400
    chart = C.histogram(train_ctx, C.HistogramInput(column="x"))
    assert "figure" not in compact_result(chart)


# ---- allowlist --------------------------------------------------------------------------------------------
def test_call_outside_the_allowlist_is_rejected_by_the_runtime_not_the_prompt(make_runtime, runs_root):
    narrow = AgentSpec(AGENT, ("duplicates",), "x")
    res, script, state, _ = run(
        make_runtime,
        reply(("profile_dataset", {})),  # a REAL tool, but not on this agent's list
        reply(("train_cv", {"family": "linear"})),  # a real tool of another agent
        reply(("no_such_tool", {})),
        reply(("submit_answer", {"text": "done"})),
        spec=narrow,
    )
    assert res.ok and res.submitted.text == "done" and res.n_errors == 3
    assert state.tool_calls == []  # nothing was executed or recorded
    msgs = tool_messages(script.requests[-1])
    assert all(m.startswith("ERROR: tool '") and "Available tools: duplicates" in m for m in msgs[:3])
    # the schemas offered to the LLM never included the forbidden tools
    assert offered_tools(script.requests[0]) == ["duplicates", "submit_answer"]
    ev = [e for e in read_trace(RunPaths.for_run(state.run_id, runs_root).trace_jsonl) if e["type"] == "tool"]
    assert [e["rejected"] for e in ev] == ["not_allowed"] * 3 and not any(e["ok"] for e in ev)


def test_per_turn_tool_subset_must_stay_inside_the_agents_allowlist(make_runtime):
    with pytest.raises(ValueError, match="not allowed"):
        run(make_runtime, tools=["duplicates", "train_cv"])


def test_allowlisted_tools_must_exist(make_runtime):
    ghost = AgentSpec(AGENT, ("duplicates", "ghost_tool"), "x")
    with pytest.raises(KeyError, match="ghost_tool"):
        run(make_runtime, spec=ghost)


# ---- arguments and errors go back to the LLM ------------------------------------------------------------
def test_bad_arguments_become_an_error_the_llm_can_correct(make_runtime):
    res, script, state, _ = run(
        make_runtime,
        reply(("profile_dataset", {"top_k": 999})),  # violates le=20
        reply(("profile_dataset", {"bogus": 1})),  # unknown field (extra=forbid)
        reply(("profile_dataset", {"top_k": 3})),  # corrected
        reply(("submit_answer", {"text": "ok"})),
    )
    assert res.ok and res.n_tool_calls == 3 and res.n_errors == 2
    errs = [m for m in tool_messages(script.requests[-1]) if m.startswith("ERROR")]
    assert "top_k" in errs[0] and "invalid arguments for profile_dataset" in errs[0]
    assert "bogus" in errs[1]
    assert len(state.tool_calls) == 1 and state.tool_calls[0].ok  # only the corrected call ran
    assert state.tool_calls[0].agent == AGENT  # the agent's name is recorded on the ToolCallRecord


def test_malformed_json_arguments_are_reported(make_runtime):
    bad = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "c0", "function": {"name": "duplicates", "arguments": "{not json"}}
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    res, script, _, _ = run(make_runtime, bad, reply(("submit_answer", {"text": "ok"})))
    assert res.ok and "not valid JSON" in tool_messages(script.requests[-1])[0]


def test_tool_exception_is_returned_not_raised_and_recorded_with_agent(make_runtime):
    res, script, state, _ = run(
        make_runtime,
        reply(("target_distribution", {"target": "nope"})),
        reply(("submit_answer", {"text": "ok"})),
    )
    assert res.ok and res.n_errors == 1
    assert (
        "ValueError" in tool_messages(script.requests[-1])[0]
        and "nope" in tool_messages(script.requests[-1])[0]
    )
    rec = state.tool_calls[0]
    assert (rec.ok, rec.agent, rec.tool) == (False, AGENT, "target_distribution")


def test_submission_is_validated_and_can_be_corrected(make_runtime):
    seen = []

    def check(a: Answer) -> list[str]:
        seen.append(a.text)
        return ["text must be 'fine'"] if a.text != "fine" else []

    sub = Submission("submit_answer", Answer, "Final.", validate=check)
    res, script, *_ = run(
        make_runtime,
        reply(("submit_answer", {"text": "x" * 50})),  # schema violation (max_length)
        reply(("submit_answer", {"text": "bad"})),  # deterministic validator says no
        reply(("submit_answer", {"text": "fine"})),
        sub=sub,
    )
    assert res.ok and seen == ["bad", "fine"] and res.n_errors == 2
    msgs = tool_messages(script.requests[-1])
    assert "text" in msgs[0] and "text must be 'fine'" in msgs[1]


def test_json_in_plain_text_is_accepted_as_the_submission(make_runtime):
    res, *_ = run(make_runtime, reply(content='```json\n{"text": "hi"}\n```'))
    assert res.ok and res.submitted.text == "hi"


def test_text_only_replies_are_nudged_then_fail(make_runtime):
    res, script, *_ = run(make_runtime, *[reply(content="I think so.")] * 5)
    assert not res.ok and res.stop_reason == "max_errors" and res.n_llm_calls == 5
    assert any(
        "Reply only by calling a tool" in m["content"]
        for m in script.requests[1]["messages"]
        if m["role"] == "user"
    )


# ---- guards ---------------------------------------------------------------------------------------------
def test_max_tool_calls_guard_leaves_only_the_submit_tool(make_runtime):
    res, script, state, _ = run(
        make_runtime,
        reply(("duplicates", {})),
        reply(("profile_dataset", {})),
        reply(("duplicates", {})),  # third call: limit is 2
        reply(("submit_answer", {"text": "ok"})),
        limits={"max_tool_calls_per_turn": 2},
    )
    assert res.ok and res.n_tool_calls == 3
    assert len(state.tool_calls) == 2  # the third was never executed
    assert offered_tools(script.requests[2]) == ["submit_answer"]  # only submit once the limit is hit
    assert "tool-call limit reached" in tool_messages(script.requests[-1])[2]  # the rejected third call


def test_max_tool_calls_guard_ends_a_turn_that_never_submits(make_runtime):
    res, _, state, _ = run(
        make_runtime,
        *[reply(("duplicates", {}))] * 10,
        limits={"max_tool_calls_per_turn": 1, "max_errors_per_turn": 3},
    )
    assert not res.ok and res.stop_reason == "max_tool_calls" and len(state.tool_calls) == 1


def test_llm_request_budget_stops_the_turn_before_another_request(make_runtime):
    res, script, state, _ = run(
        make_runtime,
        *[reply(("duplicates", {}))] * 6,
        limits={"max_llm_requests_per_run": 2},
    )
    assert not res.ok and res.stop_reason == "llm_budget"
    assert len(script.requests) == 2  # the third request was never made
    assert state.llm_usage["requests"] == 2


def test_budget_counts_requests_across_turns(make_runtime):
    script = Script(reply(("submit_answer", {"text": "a"})), reply(("submit_answer", {"text": "b"})))
    runtime, ctx, state, _ = make_runtime(script)
    state.limits = state.limits.model_copy(
        update={"agents": state.limits.agents.model_copy(update={"max_llm_requests_per_run": 1})}
    )
    first = runtime.run_turn(SPEC, step="a", task="t", ctx=ctx, submission=SUB)
    second = runtime.run_turn(SPEC, step="b", task="t", ctx=ctx, submission=SUB)
    assert first.ok and second.stop_reason == "llm_budget" and len(script.requests) == 1


# ---- trace ---------------------------------------------------------------------------------------------
def test_trace_has_one_event_per_llm_call_and_tool_call(make_runtime, runs_root):
    res, _, state, _ = run(
        make_runtime,
        reply(("duplicates", {}), pt=200, ct=40),
        reply(("submit_answer", {"text": "ok"}), pt=300, ct=10),
    )
    ev = read_trace(RunPaths.for_run(state.run_id, runs_root).trace_jsonl)
    llm = [e for e in ev if e["type"] == "llm"]
    tool = [e for e in ev if e["type"] == "tool"]
    assert len(llm) == 2 and len(tool) == 1
    assert (llm[0]["agent"], llm[0]["step"], llm[0]["prompt_tokens"], llm[0]["completion_tokens"]) == (
        AGENT,
        "s1",
        200,
        40,
    )
    assert llm[0]["model"].startswith("groq/") and llm[0]["profile"] == "dev" and "latency_s" in llm[0]
    assert (tool[0]["tool"], tool[0]["ok"], tool[0]["output_id"]) == ("duplicates", True, "duplicates-001")
    assert [e["type"] for e in ev if e["type"] in ("submit", "turn")] == ["submit", "turn"]
    assert [e["seq"] for e in ev] == list(range(1, len(ev) + 1))


def test_fallback_and_retry_events_reach_the_trace_and_a_run_warning(make_runtime, runs_root):
    class RateLimitError(Exception):
        pass

    def groq_down(kw):
        raise RateLimitError("429")

    # 5 groq failures (1 try + 4 retries) then the backup profile answers
    script = Script(*[groq_down] * 5, reply(("submit_answer", {"text": "ok"})))
    runtime, ctx, state, llm = make_runtime(script)
    res = runtime.run_turn(SPEC, step="s1", task="t", ctx=ctx, submission=SUB)
    assert res.ok
    ev = read_trace(RunPaths.for_run(state.run_id, runs_root).trace_jsonl)
    kinds = [e["event"] for e in ev if e["type"] == "llm_event"]
    assert kinds == ["retry"] * 4 + ["fallback"]
    fb = [e for e in ev if e["type"] == "llm_event" and e["event"] == "fallback"][0]
    assert (fb["from"], fb["to"], fb["error"]) == ("dev", "backup", "RateLimitError")
    llm_ev = [e for e in ev if e["type"] == "llm"][0]
    assert llm_ev["fell_back"] is True and llm_ev["profile"] == "backup"
    assert any(w.code == "LLM_FALLBACK" for w in state.warnings)
    save_state(state, runs_root)


# ---- Phase 3: token economy, fixed arguments, hooks ------------------------------------------------------------
def tool_json(kw):
    return [
        json.loads(m["content"])
        for m in kw["messages"]
        if m["role"] == "tool" and m["content"].startswith("{")
    ]


def test_old_tool_results_shrink_to_their_summary_and_the_last_two_exchanges_stay_full(make_runtime):
    res, script, *_ = run(
        make_runtime,
        reply(("profile_dataset", {})),
        reply(("duplicates", {})),
        reply(("profile_dataset", {"top_k": 2})),
        reply(("duplicates", {"exclude_columns": ["x"]})),
        reply(("submit_answer", {"text": "ok"})),
    )
    assert res.ok
    final = tool_messages(script.requests[-1])  # 4 results: the first two are OLD, the last two are full
    old = [json.loads(m) for m in final[:2]]
    full = [json.loads(m) for m in final[2:]]
    for o in old:
        assert set(o) <= {"output_id", "summary", "fields"} and o["summary"]  # one-line form
    assert old[0]["output_id"] == "profile_dataset-001" and "fields" in old[0]
    assert all(len(f) > 3 for f in full) and "n_rows" in full[0]  # full results keep their detail
    # the conversation structure is untouched: every tool call still has its answer
    msgs = script.requests[-1]["messages"]
    calls = [c["id"] for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert len(calls) == len(answered) == 4
    # earlier requests are not retroactively rewritten: the 3rd request still had two full results
    third = tool_messages(script.requests[2])
    assert len(third) == 2 and all(len(json.loads(m)) > 3 for m in third)


def test_errors_stay_visible_in_old_exchanges(make_runtime):
    res, script, *_ = run(
        make_runtime,
        reply(("profile_dataset", {"top_k": 999})),
        reply(("duplicates", {})),
        reply(("duplicates", {})),
        reply(("duplicates", {})),
        reply(("submit_answer", {"text": "ok"})),
    )
    assert res.ok
    first = tool_messages(script.requests[-1])[0]
    assert first.startswith("ERROR: invalid arguments for profile_dataset")


def test_a_single_tool_result_never_exceeds_the_token_cap(make_runtime):
    res, script, *_ = run(
        make_runtime,
        reply(("profile_dataset", {})),
        reply(("submit_answer", {"text": "ok"})),
        limits={"max_tool_result_tokens": 100},
    )
    msg = tool_messages(script.requests[-1])[0]
    assert res.ok and len(msg) <= 400  # 100 tokens at ~4 characters each


def test_fixed_args_are_hidden_from_the_schema_and_always_win(make_runtime):
    script = Script(reply(("profile_dataset", {"top_k": 9})), reply(("submit_answer", {"text": "ok"})))
    runtime, ctx, state, _ = make_runtime(script)
    res = runtime.run_turn(
        SPEC, step="s", task="t", ctx=ctx, submission=SUB, tools=["profile_dataset"], fixed_args={"top_k": 2}
    )
    assert res.ok
    schema = next(t for t in script.requests[0]["tools"] if t["function"]["name"] == "profile_dataset")
    assert "top_k" not in schema["function"]["parameters"]["properties"]
    from dsagent.core.outputs import load_output

    saved = load_output(ctx.paths, state.tool_calls[0].output_id)
    assert saved["input"]["top_k"] == 2  # the LLM sent 9; the runtime's value was used


def test_an_arg_hook_can_rewrite_or_reject_a_call(make_runtime):
    from dsagent.agents.runtime import ToolArgError

    def hook(tool, args):
        if args.get("top_k") == 13:
            raise ToolArgError("top_k 13 is unlucky")
        return {**args, "top_k": 3}

    script = Script(
        reply(("profile_dataset", {"top_k": 13})),
        reply(("profile_dataset", {"top_k": 5})),
        reply(("submit_answer", {"text": "ok"})),
    )
    runtime, ctx, state, _ = make_runtime(script)
    res = runtime.run_turn(
        SPEC, step="s", task="t", ctx=ctx, submission=SUB, tools=["profile_dataset"], arg_hook=hook
    )
    assert res.ok and res.n_errors == 1 and len(state.tool_calls) == 1
    assert "top_k 13 is unlucky" in tool_messages(script.requests[-1])[0]
    from dsagent.core.outputs import load_output

    assert load_output(ctx.paths, state.tool_calls[0].output_id)["input"]["top_k"] == 3


def test_trace_events_carry_tokens_in_out_and_cost_and_state_has_per_agent_totals(make_runtime, runs_root):
    res, _, state, runtime = run(
        make_runtime,
        reply(("duplicates", {}), pt=200, ct=40),
        reply(("submit_answer", {"text": "ok"}), pt=300, ct=10),
    )
    ev = [e for e in read_trace(RunPaths.for_run(state.run_id, runs_root).trace_jsonl) if e["type"] == "llm"]
    assert [(e["tokens_in"], e["tokens_out"]) for e in ev] == [(200, 40), (300, 10)]
    assert all("cost_usd" in e and e["tokens_in"] == e["prompt_tokens"] for e in ev)
    by = state.llm_usage["by_role"][AGENT]
    assert (by["requests"], by["prompt_tokens"], by["completion_tokens"], by["tokens"]) == (2, 500, 50, 550)
    assert state.llm_usage["by_profile"]["dev"]["tokens"] == 550


def test_shrink_result_handles_non_json_and_unknown_shapes():
    from dsagent.agents.runtime import shrink_result

    assert shrink_result("ERROR: boom") == "ERROR: boom"
    assert len(shrink_result("ERROR: " + "x" * 500)) == 240
    assert shrink_result('{"a":1}') == '{"a":1}'  # not a tool result (no output_id): left alone
    s = json.loads(
        shrink_result(json.dumps({"output_id": "t-001", "summary": "s", "a": 1, "b": [1], "c_not_shown": 3}))
    )
    assert s == {"output_id": "t-001", "summary": "s", "fields": ["a", "b"]}
