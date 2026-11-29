"""Run the full agent pipeline on a CSV and write the report.

    uv run python scripts/run_agents.py --data data/benchmarks/leaky_churn.csv \
        --goal "predict which customers will churn" --profile claude_dev

Pipeline: Principal (plan) -> Data Auditor -> Principal (review) -> Feature Engineer -> Model Builder ->
Explainer -> Critic -> (reopen once | final evaluation) -> report.

Prints a summary (plan, findings, decisions, leaderboard, tuning recommendations, Critic checklists, CV vs
held-out test, tokens / cost per agent, provider split, retries and fallbacks) and the path to the report.
Everything is also saved under ``runs/<run_id>/``: ``report.html`` (open it in a browser), ``report.md``,
``state.json``, ``trace.jsonl``, ``outputs/`` and ``artifacts/``.

Profiles (``config/llm.yaml``): claude_dev (default, Haiku for every agent), claude (Sonnet for Principal and
Critic), dev (Groq), backup (Gemini), offline (Ollama). A failing profile falls back along
claude_dev -> dev -> backup, and every fallback is logged and shown below.

``.env`` is loaded into the process environment by python-dotenv; key values are never printed. Use
``--no-cache`` when you want to MEASURE tokens, time and cost (otherwise identical requests are served from
the local response cache and cost nothing).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from dsagent.agents.graph import RunResult, run_agents
from dsagent.agents.tracing import read_trace
from dsagent.core.outputs import load_output
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefError, RefResolver
from dsagent.core.state import RunState
from dsagent.llm import load_llm_config

RULE = "-" * 100
PROFILES = ("claude_dev", "claude", "dev", "backup", "offline")


def _resolved(resolver: RefResolver, text: str) -> str:
    try:
        return resolver.resolve(text)
    except RefError as exc:  # cannot happen for accepted findings; never hide it if it does
        return f"{text}   [UNRESOLVED: {exc}]"


def _outputs(s: RunState, paths: RunPaths, tool: str, agent: str | None = None, current_pass: bool = False):
    start = s.pass_start() if current_pass else 0
    for r in s.tool_calls[start:]:
        if r.tool == tool and r.ok and (agent is None or r.agent == agent):
            doc = load_output(paths, r.output_id)
            yield r.output_id, doc.get("input") or {}, doc.get("output") or {}


def _last(s, paths, tool, agent=None, where=None, current_pass=False):
    hit = None
    for oid, inp, out in _outputs(s, paths, tool, agent, current_pass):
        if where is None or where(inp):
            hit = (oid, out)
    return hit


def _f(v, nd: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def print_plan(s: RunState) -> None:
    d = s.dataset
    print(RULE)
    print(f"RUN {s.run_id}   data: {d.filename}   rows: {d.n_rows_used}   cols: {d.n_cols}")
    print(f"goal: {s.goal.text}")
    print(
        f"target: {d.target or '(not decided)'}   task: {d.task_type or '-'}   "
        f"metric: {s.goal.metric or '(default)'}"
        + (f"   split: {d.split.strategy} {d.split.n_train}/{d.split.n_test}" if d.split else "")
    )
    print(RULE + "\nPLAN")
    if s.plan is None:
        print("  (no plan)")
        return
    for st in s.plan.steps:
        dep = f" after {','.join(st.depends_on)}" if st.depends_on else ""
        print(f"  {st.id:<4}{st.kind.value:<17}{st.agent:<17}[{st.status}] attempts={st.attempts}{dep}")
    for n in s.plan.notes:
        print(f"  note: {n}")
    for q in s.plan.questions:
        print(f"  QUESTION for you: {q}")


def print_findings(s: RunState, resolver: RefResolver) -> None:
    print(RULE + f"\nFINDINGS ({len(s.findings)})")
    for f in s.findings:
        cols = f" [{', '.join(f.columns)}]" if f.columns else ""
        print(f"  {f.id:<4}{f.severity.upper():<9}{f.agent:<17}{_resolved(resolver, f.title)}{cols}")
        print(f"       {_resolved(resolver, f.detail)}")
    print(RULE + f"\nDECISIONS ({len(s.decisions)})   auto_approve={s.auto_approve}")
    for x in s.decisions:
        print(f"  {x.id} {x.action} {x.column or '-'}   status={x.status}   findings={x.finding_ids}")
        print(f"       {_resolved(resolver, x.rationale)}")
    print(f"  columns excluded from modeling: {s.excluded_columns() or 'none'}")
    for r in s.reopens:
        print(f"  Critic reopened {r.step_id} ({r.kind.value}): {_resolved(resolver, r.reason)}")


def print_results(s: RunState, paths: RunPaths) -> None:
    if s.feature_spec:
        steps = [x["op"] for x in s.feature_spec["steps"]]
        print(RULE + f"\nFEATURE SPEC (kept): steps={steps}")
    lb = _last(s, paths, "leaderboard")
    if lb:
        _, o = lb
        print(RULE + f"\nLEADERBOARD  (CV {o['metric']} on train, mean +/- std; {o['scheme']})")
        for r in o["rows"]:
            mark = "  <- selected" if r["ref"] == o["selected_ref"] else ""
            ties = " (within 1 SE of best)" if r["within_one_se_of_best"] else ""
            params = ""
            if r["params"]:
                params = "  " + ", ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r["params"].items()
                )
            print(
                f"  {r['rank']}. {r['family']:<14}{_f(r['mean'])} +/- {_f(r['std'])}  train {_f(r['train_mean'])}"
                f"{ties}{mark}{params}"
            )
        print(f"  {o['selection_reason']}")
    curves = list(_outputs(s, paths, "validation_curve", "model_builder", current_pass=True))
    if curves:
        print(RULE + "\nTREE / DEPTH RECOMMENDATIONS (one-standard-error rule, from validation curves)")
        for oid, _, c in curves:
            r = c["recommendation"]
            print(
                f"  {c['family']} {c['param']}: recommended {r['recommended_value']:g} (best {r['best_value']:g}; {oid})"
            )
            print(f"      {r['reason']}")
    gap = _last(s, paths, "overfit_gap", current_pass=True)
    if gap:
        print(f"  overfit check ({gap[0]}): {gap[1]['explanation']}")
    op = _last(s, paths, "optuna_search", current_pass=True)
    if op:
        print(f"  optuna ({op[0]}): {op[1]['summary']}")
    sg = _last(s, paths, "shap_global")
    if sg:
        print(RULE + f"\nSHAP ({sg[0]})\n  {sg[1]['summary']}")
    for label, where in (
        ("Number verification", None),
        ("Leakage checklist (before final)", lambda i: i.get("stage", "before_final") == "before_final"),
        ("Leakage checklist (after final)", lambda i: i.get("stage") == "after_final"),
        ("Methodology checklist", None),
    ):
        tool = {"N": "verify_numbers", "L": "leakage_checklist", "M": "methodology_checklist"}[label[0]]
        hit = _last(s, paths, tool, None if "after" in label else "critic", where)
        if hit is None:
            continue
        if label.startswith("Number"):
            print(RULE + "\nCRITIC CHECKLISTS")
        print(f"  {label} ({hit[0]}): {hit[1]['summary']}")
        for c in hit[1]["checks"]:
            print(
                f"    [{'PASS' if c['passed'] else 'FAIL'}]{'*' if c['critical'] else ' '} {c['id']:<28}{c['detail']}"
            )
    print(f"  (* = critical)   Critic sign-off: {'YES' if s.critic_signoff else 'NO'}")
    fe = _last(s, paths, "final_holdout_evaluation")
    print(RULE + "\nCROSS-VALIDATION vs HELD-OUT TEST")
    if fe is None:
        print("  the final evaluation did not run")
    else:
        o = fe[1]
        print(f"  {o['summary']}")
        for m in o["metrics"]:
            print(
                f"    {m['metric']:<10} CV {_f(m['cv_mean'])} +/- {_f(m['cv_std'])}   held-out test {_f(m['test'])}"
            )


def print_accounting(res: RunResult, paths: RunPaths) -> None:
    s, u = res.state, res.llm.usage
    trace = read_trace(paths.trace_jsonl)
    print(RULE + "\nACCOUNTING")
    print(
        f"  LLM requests: {u.requests} (cache hits {u.cache_hits}, retries {u.retries}, fallbacks {u.fallbacks})"
    )
    print(
        f"  tokens: {u.total_tokens} total ({u.prompt_tokens} prompt + {u.completion_tokens} completion)   "
        f"estimated cost: ${u.cost_usd:.4f}"
    )
    print(f"  {'agent':<18}{'requests':>9}{'prompt':>9}{'completion':>12}{'total':>9}{'cost $':>10}")
    for role, b in u.by_role.items():
        print(
            f"  {role:<18}{int(b['requests']):>9}{int(b['prompt_tokens']):>9}{int(b['completion_tokens']):>12}"
            f"{int(b['tokens']):>9}{b['cost_usd']:>10.4f}"
        )
    print("  provider split:")
    for prof, b in u.by_profile.items():
        print(
            f"    {prof:<12}{int(b['requests']):>4} requests  {int(b['tokens']):>7} tokens  ${b['cost_usd']:.4f}"
        )
    for model, m in u.by_model.items():
        print(f"    {model}: {m['requests']} requests, {m['prompt_tokens']}+{m['completion_tokens']} tokens")
    n_tools = len([e for e in trace if e["type"] == "tool"])
    n_rej = len([e for e in trace if e["type"] == "tool" and not e["ok"]])
    print(
        f"  tool calls made by agents: {n_tools} ({n_rej} rejected or failed)   graph nodes: {s.graph_steps}"
    )
    print(f"  total runtime: {res.seconds:.1f}s   stop reason: {s.stop_reason}")
    events = [e for e in trace if e["type"] == "llm_event"]
    print("  retry / fallback / rate-limit events:" + (" none" if not events else ""))
    for e in events:
        extra = {k: v for k, v in e.items() if k not in ("seq", "ts", "type", "agent", "step", "event")}
        print(f"    #{e['seq']} {e['ts'][11:23]} {e['agent']}/{e['step']}: {e['event']} {extra}")
    waited = sum(e.get("seconds", 0) for e in events if e["event"] == "rate_limit_wait")
    if waited:
        print(f"    (rate-limit guard slept {waited:.1f}s in total)")
    if s.warnings:
        print("  warnings:")
        for w in s.warnings:
            print(f"    [{w.code}] {w.message}")


def print_report(res: RunResult, runs_root: Path) -> None:
    s: RunState = res.state
    paths = RunPaths.for_run(s.run_id, runs_root)
    resolver = RefResolver(paths, s)
    print_plan(s)
    print_findings(s, resolver)
    print_results(s, paths)
    print_accounting(res, paths)
    print(RULE)
    report = paths.dir / "report.html"
    if report.exists():
        print(f"REPORT: {report.resolve()}")
        print(
            f"  open it:  start {report.resolve()}      (Markdown version: {(paths.dir / 'report.md').resolve()})"
        )
    else:
        print(f"no report was produced ({s.stop_reason})")
    print(f"saved: {paths.state_json}\n       {paths.trace_jsonl}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="CSV / Parquet / Excel file")
    ap.add_argument("--goal", required=True, help='what you want, e.g. "predict which customers will churn"')
    ap.add_argument("--target", help="target column (otherwise the Principal picks one, or asks)")
    ap.add_argument("--metric", help="primary metric (otherwise the Principal picks one)")
    ap.add_argument("--time-column", help="time column: makes the held-out split time-ordered")
    ap.add_argument(
        "--profile",
        choices=PROFILES,
        help="LLM profile from config/llm.yaml (default: active_profile there, claude_dev)",
    )
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--run-id")
    ap.add_argument("--no-auto-approve", action="store_true", help="Principal decisions wait for approval")
    ap.add_argument(
        "--no-cache", action="store_true", help="disable the LLM response cache (to measure a run)"
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="log LLM/tool activity")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s"
    )
    load_dotenv()  # fills os.environ only; values are never echoed

    cfg = load_llm_config()
    print(
        f"LLM profile: {args.profile or cfg.active_profile}   fallback chain: {' -> '.join(cfg.fallback_order)}"
    )
    res = run_agents(
        args.data,
        args.goal,
        target=args.target,
        metric=args.metric,
        time_column=args.time_column,
        profile=args.profile,
        runs_root=args.runs_dir,
        run_id=args.run_id,
        auto_approve=not args.no_auto_approve,
        enable_cache=False if args.no_cache else None,
    )
    print_report(res, Path(args.runs_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
