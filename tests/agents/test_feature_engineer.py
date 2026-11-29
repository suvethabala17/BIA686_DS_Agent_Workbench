"""Feature Engineer: exclusions can never reach a spec, and a candidate is kept only if it beats the plain
baseline by more than one standard error. Scripted LLM, real tools, a dataset where an interaction truly wins."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from dsagent.agents.feature_engineer import (
    FE_SPEC,
    SpecGuard,
    baseline_spec,
    run_feature_step,
    use_baseline_spec,
)
from dsagent.agents.runtime import AgentRuntime, ToolArgError
from dsagent.agents.tracing import Tracer
from dsagent.core.context import ToolContext
from dsagent.core.paths import RunPaths
from dsagent.core.plan import validate_plan
from dsagent.core.run import create_run
from dsagent.core.state import Decision, Plan, PlanStep, StepKind
from dsagent.tools.features import FeatureSpec, spec_input_columns
from tests.agents.conftest import Script, make_llm, offered_tools, reply

PRODUCT = {"steps": [{"op": "interaction", "columns": ["x1", "x2", "x4"], "name": "x1_x2_x4"}]}
NOOP = {"steps": [{"op": "log", "columns": ["x3"]}]}  # a monotone change trees do not care about
OTHER = {"steps": [{"op": "ratio", "numerator": "x1", "denominator": "x3", "name": "r13"}]}


@pytest.fixture
def xor_run(tmp_path, runs_root, keys):
    """y = sign(x1 * x2 * x4) with a little label noise: an explicit product feature clearly helps trees."""
    rng = np.random.default_rng(7)
    n = 500
    x1, x2, x3, x4 = (rng.normal(size=n) for _ in range(4))
    y = (x1 * x2 * x4 > 0).astype(int)
    flip = rng.random(n) < 0.04
    y = np.where(flip, 1 - y, y)
    df = pl.DataFrame(
        {
            "x1": x1.round(4),
            "x2": x2.round(4),
            "x3": (x3 + 5).round(4),
            "x4": x4.round(4),
            "leak": y * 1.0,
            "y": y,
        }
    )
    csv = tmp_path / "xor.csv"
    df.write_csv(csv)
    state = create_run(csv, goal="predict y", target="y", runs_root=runs_root, run_id="t-xor")
    state.decisions.append(
        Decision(id="D1", action="exclude_column", column="leak", rationale="Leaky.", status="approved")
    )
    return state


def env(state, runs_root, script):
    llm = make_llm(script, state.run_id)
    runtime = AgentRuntime(llm, state, Tracer(RunPaths.for_run(state.run_id, runs_root).trace_jsonl))
    ctx = ToolContext.from_run(state, runs_root)
    step = PlanStep(id="s3", kind=StepKind.features, agent="feature_engineer")
    state.plan = validate_plan(Plan(steps=[step]))
    return runtime, ctx, next(s for s in state.plan.steps if s.kind == StepKind.features)


def evals(kw):
    return [
        json.loads(m["content"])
        for m in kw["messages"]
        if m["role"] == "tool"
        and m["content"].startswith("{")
        and json.loads(m["content"]).get("output_id", "").startswith("evaluate_feature_set_cv-")
    ]


def submit(choose, *, evidence_field="verdict"):
    """A scripted final reply: ``choose(evals) -> spec_id or None``, one finding citing the last evaluation."""

    def make(kw):
        ev = evals(kw)
        oid = ev[-1]["output_id"]
        return reply(
            (
                "submit_features",
                {
                    "chosen_spec_id": choose(ev),
                    "findings": [
                        {
                            "category": "feature",
                            "severity": "info",
                            "title": "Feature set comparison",
                            "detail": f"Result: {{{{ref:{oid}.{evidence_field}}}}}",
                            "evidence": [{"output_id": oid, "field": evidence_field}],
                        }
                    ],
                },
            )
        )

    return make


def spec_id_of(raw: dict, state) -> str:
    """The id the system gives a candidate (exclusions applied)."""
    from dsagent.tools.features import with_exclusions

    return with_exclusions(FeatureSpec.model_validate(raw), state.excluded_columns()).spec_id


# ---- the winner is kept ---------------------------------------------------------------------------------------
def test_a_candidate_that_beats_the_baseline_by_more_than_one_se_is_kept(xor_run, runs_root):
    winner = spec_id_of(PRODUCT, xor_run)

    def pick(ev):
        wins = [e for e in ev if e.get("beats_compared") is True]
        return wins[-1]["scored"]["spec_id"] if wins else None

    script = Script(
        reply(("evaluate_feature_set_cv", {"spec": PRODUCT}), ("evaluate_feature_set_cv", {"spec": NOOP})),
        submit(pick),
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    res = run_feature_step(runtime, xor_run, step, ctx)
    assert res.ok, res.error
    assert FeatureSpec.model_validate(xor_run.feature_spec).spec_id == winner
    assert [f.agent for f in xor_run.findings] == ["feature_engineer"] and xor_run.findings[
        0
    ].category == "feature"
    first = xor_run.tool_calls[0]  # the baseline was scored by CODE, before the agent's first request
    assert (first.tool, first.agent) == ("evaluate_feature_set_cv", "feature_engineer")
    # the exclusion was applied to the winning spec by code: the agent never mentioned `leak`
    assert any(s["op"] == "drop" and "leak" in s["columns"] for s in xor_run.feature_spec["steps"])
    reads = spec_input_columns(FeatureSpec.model_validate(xor_run.feature_spec), ctx.columns, "y")
    assert "leak" not in reads and {"x1", "x2", "x4"} <= set(reads)


def test_the_tools_own_verdict_decides_not_the_agent(xor_run, runs_root):
    script = Script(reply(("evaluate_feature_set_cv", {"spec": PRODUCT})), submit(lambda ev: None))
    runtime, ctx, step = env(xor_run, runs_root, script)
    res = run_feature_step(runtime, xor_run, step, ctx)
    assert res.ok
    out = evals(script.requests[-1])[-1]
    assert out["beats_compared"] is True and out["gain"] > out["se"] > 0 and out["compared"]["spec_id"]
    # the agent was free to decline a winner (null = baseline), which is allowed
    assert FeatureSpec.model_validate(xor_run.feature_spec) == baseline_spec(xor_run)


# ---- a non-winner cannot be kept ------------------------------------------------------------------------------
def test_a_candidate_within_one_se_cannot_be_kept(xor_run, runs_root):
    noop = spec_id_of(NOOP, xor_run)
    script = Script(
        reply(("evaluate_feature_set_cv", {"spec": NOOP})),
        submit(lambda ev: noop),  # the agent claims the no-op helps: the tool output says otherwise
        submit(lambda ev: None),  # ... and corrects itself
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    res = run_feature_step(runtime, xor_run, step, ctx)
    assert res.ok and res.n_errors == 1
    err = [
        m["content"]
        for m in script.requests[-1]["messages"]
        if m["role"] == "tool" and "rejected" in m["content"]
    ]
    assert err and "did not beat the baseline spec by more than one standard error" in err[0]
    assert FeatureSpec.model_validate(xor_run.feature_spec) == baseline_spec(xor_run)


def test_an_id_that_was_never_evaluated_is_refused(xor_run, runs_root):
    script = Script(
        reply(("evaluate_feature_set_cv", {"spec": NOOP})),
        submit(lambda ev: "0123456789"),
        submit(lambda ev: None),
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    assert run_feature_step(runtime, xor_run, step, ctx).ok
    err = "".join(m["content"] for m in script.requests[-1]["messages"] if m["role"] == "tool")
    assert "is not a candidate you evaluated" in err


# ---- the guard ------------------------------------------------------------------------------------------------
def test_a_spec_that_reads_an_excluded_column_is_rejected_even_inside_a_ratio(xor_run, runs_root):
    sneaky = {"steps": [{"op": "ratio", "numerator": "leak", "denominator": "x3", "name": "leak_per_x3"}]}
    script = Script(
        reply(("evaluate_feature_set_cv", {"spec": sneaky})),
        reply(("evaluate_feature_set_cv", {"spec": NOOP})),
        submit(lambda ev: None),
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    res = run_feature_step(runtime, xor_run, step, ctx)
    assert res.ok and res.n_errors == 1
    msgs = [m["content"] for m in script.requests[1]["messages"] if m["role"] == "tool"]
    assert any("reads excluded column(s) ['leak']" in m for m in msgs)
    assert not any(
        r.tool == "evaluate_feature_set_cv" and "leak_per" in r.input_hash for r in xor_run.tool_calls
    )


def test_at_most_two_candidates_may_be_tried(xor_run, runs_root):
    script = Script(
        reply(
            ("evaluate_feature_set_cv", {"spec": PRODUCT}),
            ("evaluate_feature_set_cv", {"spec": NOOP}),
            ("evaluate_feature_set_cv", {"spec": OTHER}),  # the third distinct candidate
        ),
        submit(lambda ev: None),
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    res = run_feature_step(runtime, xor_run, step, ctx)
    assert res.ok and res.n_errors == 1
    msg = [
        m["content"]
        for m in script.requests[-1]["messages"]
        if m["role"] == "tool" and "at most" in m["content"]
    ]
    assert msg and "at most 2 candidate specs" in msg[0]


def test_repeating_a_candidate_is_not_a_new_candidate(xor_run, runs_root):
    script = Script(
        reply(
            ("evaluate_feature_set_cv", {"spec": PRODUCT}),
            ("evaluate_feature_set_cv", {"spec": NOOP}),
            ("evaluate_feature_set_cv", {"spec": PRODUCT}),
        ),
        submit(lambda ev: None),
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    assert run_feature_step(runtime, xor_run, step, ctx).n_errors == 0


def test_spec_guard_rewrites_every_spec_and_pins_the_baseline(xor_run, runs_root):
    ctx = ToolContext.from_run(xor_run, runs_root)
    guard = SpecGuard(xor_run, ctx)
    out = guard("evaluate_feature_set_cv", {"spec": NOOP, "family": "random_forest"})
    spec = FeatureSpec.model_validate(out["spec"])
    assert any(s.op == "drop" and "leak" in s.columns for s in spec.steps)
    assert FeatureSpec.model_validate(out["compare_to"]) == baseline_spec(xor_run)
    assert (
        guard("validate_feature_spec", {})["spec"]["steps"][0]["op"] == "drop"
    )  # default spec gets the drop too
    with pytest.raises(ToolArgError, match="reads excluded"):
        guard("build_pipeline", {"spec": {"steps": [{"op": "interaction", "columns": ["leak", "x1"]}]}})
    with pytest.raises(ToolArgError, match="invalid spec"):
        guard("evaluate_feature_set_cv", {"spec": {"steps": [{"op": "run_python", "code": "x"}]}})


def test_the_family_is_fixed_by_the_system_and_hidden_from_the_llm(xor_run, runs_root):
    script = Script(
        reply(("evaluate_feature_set_cv", {"spec": NOOP, "family": "linear"})), submit(lambda ev: None)
    )
    runtime, ctx, step = env(xor_run, runs_root, script)
    run_feature_step(runtime, xor_run, step, ctx)
    tool = next(t for t in script.requests[0]["tools"] if t["function"]["name"] == "evaluate_feature_set_cv")
    props = tool["function"]["parameters"]["properties"]
    assert "family" not in props and "spec" in props
    assert set(offered_tools(script.requests[0])) == set(FE_SPEC.allowed_tools) | {"submit_features"}
    assert evals(script.requests[-1])[-1]["family"] == "lightgbm"  # the LLM asked for linear; the system won


def test_when_the_agent_cannot_finish_the_baseline_spec_is_the_fallback(xor_run):
    use_baseline_spec(xor_run)
    assert FeatureSpec.model_validate(xor_run.feature_spec) == baseline_spec(xor_run)
    assert "leak" not in spec_input_columns(
        FeatureSpec.model_validate(xor_run.feature_spec), list(xor_run.dataset.columns), "y"
    )
