"""Dashboard views: turn a run (RunState + saved tool outputs + trace) into the JSON documents the web UI draws.

Rules (same as the service layer): nothing here calculates a statistic. Numbers are copied from tool outputs;
text is formatted from them by ``dsagent.api.plain``. A value that does not exist is ``None`` and the page shows
an em dash. Reads only; nothing is written.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import polars as pl

from dsagent import service
from dsagent.agents.chat import MAX_QUESTIONS
from dsagent.agents.feature_engineer import MAX_CANDIDATES
from dsagent.api import plain
from dsagent.core.display import family_label, name_families
from dsagent.core.goals import with_parsed_targets
from dsagent.core.playbooks import AGENT_PROMPT_KEYS, PlaybookError, load_agent_prompt, validate_playbooks
from dsagent.core.state import RunState
from dsagent.service import ServiceError
from dsagent.tools.critique import goal_target_status
from dsagent.tools.export import pipeline_from_state

logger = logging.getLogger("dsagent.api.views")

# The agent team shown on the left. (id, label, one-line role, service stage ids it covers)
TEAM: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("principal", "Principal", "Plans the run and reviews what the specialists found", ("plan", "review")),
    ("auditor", "Data Auditor", "Profiles the data and hunts for quality problems", ("audit",)),
    ("guard", "Leakage Guard", "Code policy: blocks columns that give away the answer", ()),
    ("features", "Feature Engineer", "Tries new feature ideas and keeps only real gains", ("features",)),
    ("models", "Model Builder", "Compares models and tunes the best one", ("models",)),
    ("explain", "Explainer", "Shows what drives the predictions", ("explain",)),
    ("critic", "Critic", "Reviews the work before the final exam", ("critic",)),
    ("final", "Final Evaluation", "One look at the held-out data", ("final",)),
    ("report", "Report", "Fills the report template from tool results", ("report",)),
]
TEAM_PLAIN = {
    "principal": "The project lead",
    "auditor": "Checks the data for problems",
    "guard": "Spots columns that cheat",
    "features": "Builds better inputs",
    "models": "Picks and tunes the model",
    "explain": "Explains why it predicts what it does",
    "critic": "Double-checks everything",
    "final": "The held-out exam",
    "report": "Writes it up",
}
CLUSTERING_HIDDEN = ("features", "final")
CLUSTERING_TEAM = {  # (label, role, plain role)
    "guard": ("ID Guard", "Code policy: keeps IDs and constant columns out", "Keeps ID numbers out"),
    "models": (
        "Model Builder (clustering)",
        "Chooses the number of groups and fits them",
        "Finds the groups",
    ),
    "explain": ("Explainer", "Names each segment from its profile", "Names the groups"),
}
AGENT_TO_GROUP = {
    "principal": "principal",
    "data_auditor": "auditor",
    "policy": "guard",
    "user": "guard",  # a human reviewer's decisions sit with the leakage guard
    "feature_engineer": "features",
    "model_builder": "models",
    "explainer": "explain",
    "critic": "critic",
}
NODE_TO_GROUP = {
    "intake": "principal",
    "principal_plan": "principal",
    "principal_review": "principal",
    "human_review": "guard",
    "data_auditor": "auditor",
    "feature_engineer": "features",
    "model_builder": "models",
    "explainer": "explain",
    "critic": "critic",
    "final_evaluation": "final",
    "report": "report",
    "finish": "report",
}
FINAL_TOOLS = {"final_holdout_evaluation", "export_pipeline_code"}
REPORT_TOOLS = {"render_report"}
GROUP_LABEL = {g: label for g, label, _, _ in TEAM}


# ======================================================================================================
# live status
# ======================================================================================================
def _warn_groups(state: RunState | None) -> dict[str, int]:
    out: dict[str, int] = {}
    if state is None:
        return out
    for w in state.warnings:
        if w.code == "LLM_FALLBACK":
            continue
        g = AGENT_TO_GROUP.get(w.source)
        if g:
            out[g] = out.get(g, 0) + 1
    return out


def team_status(st: service.RunStatus, state: RunState | None) -> list[dict[str, Any]]:
    sm = {s.id: s for s in st.stages}
    n_blocked = len(state.excluded_columns()) if state is not None else 0
    has_policy = bool(state and any(d.agent == "policy" for d in state.decisions))
    warns = _warn_groups(state)
    out: list[dict[str, Any]] = []
    clustering = state is not None and state.is_clustering
    for gid, label, role, stage_ids in TEAM:
        if clustering and gid in CLUSTERING_HIDDEN:  # no target: no feature search and no held-out exam
            continue
        plain_role = TEAM_PLAIN[gid]
        if clustering and gid in CLUSTERING_TEAM:
            label, role, plain_role = CLUSTERING_TEAM[gid]
        subs = [sm[s] for s in stage_ids if s in sm]
        seconds = round(sum(s.seconds for s in subs), 1)
        badge: str | None = None
        if gid == "guard":
            review, audit = sm.get("review"), sm.get("audit")
            if audit and audit.status == "pending":
                status = "pending"
            elif review and review.status == "running":
                status = "running"
            elif (review and review.status == "done") or has_policy:
                status = "done"
            elif st.done:
                status = "skipped"
            else:
                status = "pending"
            if status == "done" and n_blocked:
                status, badge = "warning", f"{n_blocked} blocked"
            elif status == "done":
                badge = "all clear"
        elif gid == "principal":
            plan = sm.get("plan")
            if any(s.status == "running" for s in subs):
                status = "running"
            elif any(s.status == "failed" for s in subs):
                status = "failed"
            elif plan and plan.status == "done":
                status = "done"
            else:
                status = plan.status if plan else "pending"
        else:
            statuses = [s.status for s in subs]
            status = (
                "running" if "running" in statuses
                else "failed" if "failed" in statuses
                else "done" if statuses and all(x == "done" for x in statuses)
                else "skipped" if statuses and all(x == "skipped" for x in statuses)
                else "pending"
            )  # fmt: skip
            if gid == "critic" and status == "done" and state is not None:
                if state.reopens:
                    status, badge = "warning", "sent work back"
                elif not state.critic_signoff:
                    status, badge = "warning", "no sign-off"
                else:
                    badge = "signed off"
        if status in ("done", "skipped") and warns.get(gid):
            status, badge = "warning", f"{warns[gid]} warning{'s' if warns[gid] != 1 else ''}"
        out.append(
            {
                "id": gid,
                "label": "Model Builder (+ tuning)" if gid == "models" and not clustering else label,
                "role": role,
                "plain": plain_role,
                "status": status,
                "seconds": seconds,
                "runs": max((s.runs for s in subs), default=0),
                "badge": badge,
            }
        )
    return out


def _group(agent: str | None, step: str | None, tool: str | None, node: str | None) -> str:
    if node:
        return NODE_TO_GROUP.get(node, "principal")
    if tool in FINAL_TOOLS:
        return "final"
    if tool in REPORT_TOOLS:
        return "report"
    g = AGENT_TO_GROUP.get(agent or "", "principal")
    if g == "principal" and step in ("final_evaluation", "report"):
        return "final" if step == "final_evaluation" else "report"
    return g


def _short_model(model: str | None) -> str:
    return (model or "").split("/")[-1]


def _trace_event(e: dict[str, Any]) -> dict[str, Any] | None:
    typ = e.get("type")
    agent, step, tool, node = e.get("agent"), e.get("step"), e.get("tool"), e.get("node")
    base: dict[str, Any] = {
        "id": f"t{e['seq']}",
        "ts": e.get("ts"),
        "agent": agent or "system",
        "agent_label": service.AGENT_LABELS.get(agent or "", "System"),
        "group": _group(agent, step, tool, node),
    }
    if typ == "node_start":
        label = next((lbl for _, lbl, nodes, _ in service.STAGES if node in nodes), node)
        return {**base, "kind": "node", "text": f"{label} started", "node": node}
    if typ == "node":
        label = next((lbl for _, lbl, nodes, _ in service.STAGES if node in nodes), node)
        return {
            **base,
            "kind": "node",
            "text": f"{label} finished",
            "seconds": e.get("seconds"),
            "node": node,
        }
    if typ == "llm":
        flags = [f for f, on in (("cache hit", e.get("cache_hit")), ("fallback", e.get("fell_back"))) if on]
        return {
            **base,
            "kind": "llm",
            "text": "LLM request" + (f" ({', '.join(flags)})" if flags else ""),
            "model": _short_model(e.get("model")),
            "tokens_in": e.get("tokens_in", e.get("prompt_tokens")),
            "tokens_out": e.get("tokens_out", e.get("completion_tokens")),
            "cost_usd": e.get("cost_usd"),
            "seconds": e.get("latency_s"),
            "ok": e.get("ok", True),
        }
    if typ == "tool":
        return {
            **base,
            "kind": "tool",
            "text": e.get("rejected") and f"{tool} rejected ({e['rejected']})" or str(tool),
            "tool": tool,
            "ok": bool(e.get("ok", True)),
            "seconds": e.get("seconds"),
            "output_id": e.get("output_id"),
            "error": e.get("error"),
        }
    if typ == "submit":
        return {
            **base,
            "kind": "submit",
            "text": f"submitted {e.get('name')}",
            "ok": bool(e.get("ok", True)),
            "error": e.get("error"),
        }
    if typ == "policy":
        cols = ", ".join(e.get("columns") or [])
        return {**base, "agent": "policy", "agent_label": "Policy (code)", "group": "guard", "kind": "policy",
                "text": f"Leakage Guard blocked {cols}", "ok": True}  # fmt: skip
    if typ == "recovery":
        what = str(e.get("recovery", "")).replace("_", " ")
        return {
            **base,
            "kind": "recovery",
            "text": f"{what.capitalize()} ({e.get('step')}): {e.get('action')}",
            "reason": e.get("reason"),
            "ok": bool(e.get("ok", True)),
        }
    if typ == "playbook":
        why = "; ".join(e.get("reasons") or [])
        verb = "added to" if e.get("injected") else "matched for"
        return {
            **base,
            "kind": "playbook",
            "text": f"Playbook {e.get('name')} {verb} {base['agent_label']}: {why}",
            "ok": True,
        }
    if typ == "turn":
        return {
            **base,
            "kind": "turn",
            "text": f"turn ended ({e.get('stop_reason')}): {e.get('n_llm_calls', 0)} LLM and {e.get('n_tool_calls', 0)} tool calls",
            "seconds": e.get("seconds"),
            "ok": bool(e.get("ok", True)),
        }
    if typ == "llm_event" and e.get("event") in ("retry", "fallback", "profile_skipped"):
        return {
            **base,
            "kind": "warn",
            "text": f"LLM adapter: {e['event']}" + (f" ({e.get('error')})" if e.get("error") else ""),
            "ok": False,
        }
    return None


def events_since(
    run_key: str, cursor: str | None = None, limit: int = 600
) -> tuple[list[dict[str, Any]], str]:
    """Live-log events newer than ``cursor`` (``"<trace seq>.<tool index>"``) and the new cursor.

    Two sources: the trace file (LLM requests, agent tool calls, stage boundaries) and the run's tool-call
    records (which include the tools the code runs for an agent, like the model battery). A tool call that is in
    both appears once."""
    paths = service._paths(run_key)
    try:
        t_cur, c_cur = (int(x) for x in (cursor or "0.0").split("."))
    except ValueError:
        t_cur = c_cur = 0
    trace = service._read_trace(paths)
    state = service._read_state(paths)
    traced_tools = {e.get("output_id") for e in trace if e.get("type") == "tool" and e.get("output_id")}
    out: list[dict[str, Any]] = []
    for e in trace:
        if e["seq"] > t_cur and (ev := _trace_event(e)) is not None:
            out.append(ev)
    new_t = max([t_cur] + [e["seq"] for e in trace])
    new_c = c_cur
    if state is not None:
        for i, r in enumerate(state.tool_calls, start=1):
            new_c = max(new_c, i)
            if i <= c_cur or r.output_id in traced_tools:
                continue
            out.append(
                {
                    "id": f"c{i}",
                    "ts": r.started_at.isoformat(timespec="milliseconds"),
                    "agent": r.agent or "system",
                    "agent_label": service.AGENT_LABELS.get(r.agent or "", r.agent or "System"),
                    "group": _group(r.agent, None, r.tool, None),
                    "kind": "tool",
                    "text": r.tool,
                    "tool": r.tool,
                    "ok": r.ok,
                    "seconds": round(r.seconds, 2),
                    "output_id": r.output_id,
                    "error": r.error,
                }
            )
    out.sort(key=lambda ev: (ev.get("ts") or "", ev["id"]))
    return out[-limit:], f"{new_t}.{new_c}"


def status_view(run_key: str, cursor: str | None = None) -> dict[str, Any]:
    """Everything the live parts of the page need in one cheap call."""
    st = service.get_status(run_key, tool_limit=0)
    state = service._read_state(service._paths(run_key))
    team = team_status(st, state)
    counted = [t for t in team if t["status"] != "skipped"]
    n_done = sum(1 for t in counted if t["status"] in ("done", "warning"))
    events, new_cursor = events_since(run_key, cursor)
    everything = events if not cursor or cursor == "0.0" else events_since(run_key, None, limit=10**6)[0]
    stats: dict[str, dict[str, Any]] = {}
    for ev in everything:  # per-agent totals of values the trace recorded (sums only; nothing is estimated)
        g = stats.setdefault(
            ev["group"], {"llm_requests": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "tools": {}}
        )
        if ev["kind"] == "llm":
            g["llm_requests"] += 1
            g["tokens_in"] += int(ev.get("tokens_in") or 0)
            g["tokens_out"] += int(ev.get("tokens_out") or 0)
            g["cost_usd"] += float(ev.get("cost_usd") or 0.0)
        elif ev["kind"] == "tool":
            g["tools"][ev["tool"]] = g["tools"].get(ev["tool"], 0) + 1
    current = next((t for t in team if t["status"] == "running"), None)
    d = st.model_dump(exclude={"tools", "stages"})
    return {
        **d,
        "tokens": st.tokens_in + st.tokens_out,
        "team": team,
        "current": {"id": current["id"], "label": current["label"]} if current else None,
        "progress": {
            "done": n_done,
            "total": len(counted) or len(team),
            "pct": round(100 * n_done / max(len(counted) or len(team), 1)),
        },
        "events": events,
        "cursor": new_cursor,
        "group_stats": stats,
    }


# ======================================================================================================
# the results document
# ======================================================================================================
def _last_out(outs: service._Outputs, tool: str) -> dict[str, Any] | None:
    got = outs.last(tool)
    return got[2] if got else None


def _blocked_columns(d: dict[str, Any], leak: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows = {r["column"]: r for r in (leak or {}).get("rows", [])}
    by_col: dict[str, dict[str, Any]] = {}
    for dec in d["decisions"]:
        if dec["column"] and dec["column"] in d["excluded_columns"] and dec["action"] == "exclude_column":
            cur = by_col.get(dec["column"])
            if cur is None or dec["by"] == "policy":  # policy wins: it is the guarantee
                by_col[dec["column"]] = dec
    out = []
    for col in d["excluded_columns"]:
        dec = by_col.get(col, {})
        row = rows.get(col, {})
        evidence = dec.get("evidence") or []
        out.append(
            {
                "column": col,
                "plain_reason": plain.exclusion_reason(
                    dec.get("by", "principal"),
                    evidence[0]["tool"] if evidence else None,
                    dec.get("rationale", ""),
                    d["dataset"].get("target"),
                ),
                "by": dec.get("by", "principal"),
                "rationale": dec.get("rationale", ""),
                "screen_score": row.get("cv_score"),
                "screen_metric": row.get("metric"),
                "screen_chance": row.get("chance"),
                "screen_severity": row.get("severity"),
            }
        )
    return out


_TECH_TEXT = re.compile(
    r"\b(plan(?:\s+step)?\s+rationale|rationale prose|number[- ]format|bare (?:target )?(?:number|figure)s?|"
    r"placeholder|formatting)\b",
    re.IGNORECASE,
)
_TECH_CHECKS = ("plan_text_clean",)


def is_technical_note(f: dict[str, Any]) -> bool:
    """A finding about the run's own bookkeeping (e.g. a number typed into a plan rationale instead of a tool
    reference) rather than about the data or the model. Shown under "Technical notes", not in the main list.
    Never a critical or high finding."""
    if f.get("severity") in ("critical", "high"):
        return False
    ev = f.get("evidence") or []
    meta_only = bool(ev) and all(str(e.get("output_id", "")).startswith("verify_numbers-") for e in ev)
    cites_tech = any(any(c in str(e.get("field", "")) for c in _TECH_CHECKS) for e in ev)
    return meta_only or cites_tech or bool(_TECH_TEXT.search(f"{f.get('title', '')} {f.get('detail', '')}"))


def build_dashboard(run_key: str) -> dict[str, Any]:
    """The single document behind every panel. Safe on a run that is still going: sections that do not exist
    yet are empty or ``None``."""
    res = service.load_results(run_key)
    d = res.model_dump()
    paths = service._paths(run_key)
    state = service._read_state(paths)
    assert state is not None  # load_results raised otherwise
    outs = service._Outputs(paths, state)
    ds, h = d["dataset"], d["headline"]
    task = state.dataset.task_type

    thr = _last_out(outs, "threshold_analysis")
    cal = _last_out(outs, "calibration_check")
    leak = _last_out(outs, "single_feature_leakage_screen")
    prof = _last_out(outs, "profile_dataset")
    roc, cm, resid = (_last_out(outs, t) for t in ("roc_curve", "confusion_matrix_cv", "residuals_cv"))
    positive = (
        (thr or {}).get("positive_class")
        or (cal or {}).get("positive_class")
        or d["explain"].get("class_label")
    )
    prevalence = (thr or {}).get("positive_rate")
    if prevalence is None and h.get("metric") == "pr_auc":
        prevalence = h.get("baseline")  # a dummy's average precision equals the positive share

    # ---- KPI cards ----
    st = service.get_status(run_key, tool_limit=0)
    # the Leakage Guard runs when the Principal's review starts; before that there is nothing to report
    guard_ran = any(s.id == "review" and s.status in ("running", "done") for s in st.stages) or bool(
        state.decisions
    )
    n_features = (ds["cols"] - 1) if ds.get("cols") else None
    blocked = _blocked_columns(d, leak)
    cands = d["features"]["candidates"]
    tested = [c for c in cands if c["baseline_mean"] is not None]
    kept = [c for c in tested if c["kept"]]
    gain = max((c["gain"] for c in kept if c["gain"] is not None), default=None)
    checklists = d["critic"]["checklists"]
    n_checks = sum(len(c["checks"]) for c in checklists)
    n_pass = sum(1 for c in checklists for k in c["checks"] if k["passed"])
    crit_failed = sum(1 for c in checklists for k in c["checks"] if not k["passed"] and k["critical"])
    kpis = {
        "champion": {
            "family": h.get("selected_model"),
            "metric": h.get("metric"),
            "metric_label": plain.metric_name(h.get("metric")) if h.get("metric") else None,
            "higher_is_better": h.get("higher_is_better"),
            "cv_mean": h.get("cv_mean"),
            "cv_std": h.get("cv_std"),
            "test_score": h.get("test_score"),
            "test_delta": h.get("test_delta"),
            "within_cv_noise": h.get("within_cv_noise"),
            "baseline": h.get("baseline"),
            "n_test": h.get("n_test"),
            "reason": name_families(d["models"].get("selection_reason"), task),
            "tip": plain.champion_tip(
                h.get("selected_model"),
                h.get("metric"),
                h.get("cv_mean"),
                h.get("test_score"),
                h.get("n_test"),
                h.get("within_cv_noise"),
                target=ds.get("target"),
                positive=positive,
                prevalence=prevalence,
                task=task,
            ),
            "label": family_label(h.get("selected_model"), task) or None,
        },
        "leakage": {
            "n_blocked": len(blocked) if guard_ran else None,
            "n_clean": (n_features - len(blocked)) if (guard_ran and n_features is not None) else None,
            "n_features": n_features,
            "blocked": blocked,
            "overridden": d["overridden"],
            "tip": plain.leakage_tip(blocked, n_features, ds.get("target")),
        },
        "features": {
            "tested": len(tested) if cands else None,
            "kept": len(kept) if cands else None,
            "rejected": (len(tested) - len(kept)) if cands else None,
            "gain": gain,
            "metric": plain.metric_name(d["features"].get("metric")),
            "kept_baseline": d["features"].get("kept_baseline") if cands else None,
            "baseline_mean": d["features"].get("baseline_mean"),
            "tip": plain.features_tip(len(tested), len(kept), gain, d["features"].get("metric")),
        },
        "critic": {
            "passed": n_pass if n_checks else None,
            "total": n_checks or None,
            "critical_failed": crit_failed if n_checks else None,
            "signoff": bool(d["critic"]["signoff"]),
            "brier": (cal or {}).get("brier"),
            "brier_reference": (cal or {}).get("brier_reference"),
            "ece": (cal or {}).get("ece"),
            "calibration": (cal or {}).get("verdict"),
            "tip": plain.critic_tip(
                n_pass,
                n_checks,
                bool(d["critic"]["signoff"]),
                (cal or {}).get("brier"),
                (cal or {}).get("brier_reference"),
                (cal or {}).get("verdict"),
            ),
        },
    }
    # ---- goal check (user-stated targets, read from threshold_analysis on the selected model) ----
    shown = state
    if not state.goal.targets():  # a run made before targets were parsed at upload: parse its goal text now
        shown = state.model_copy(update={"goal": with_parsed_targets(state.goal.model_copy(deep=True))})
    goal_rows = goal_target_status(shown, paths)
    kpis["goal_check"] = (
        {
            "targets": [g.model_dump() for g in goal_rows],
            "all_met": all(g.status == "met" for g in goal_rows),
            "tip": plain.goal_check_tip(goal_rows),
        }
        if goal_rows
        else None
    )

    # ---- diagnostics tab ----
    ex = d["explain"]
    latest: dict[tuple[Any, Any], dict[str, Any]] = {}
    for c in d["tuning"][
        "curves"
    ]:  # a retried tuning step re-runs its curves: show each one once (the latest)
        latest.pop((c.get("family"), c.get("param")), None)
        latest[(c.get("family"), c.get("param"))] = c
    curves = [
        {**{k: v for k, v in c.items() if k != "figure"}, "tip": plain.curve_tip(c)} for c in latest.values()
    ]
    op = d["tuning"]["optuna"]
    crit_findings = [f for f in d["findings"] if f["agent"] == "critic"]
    failed = [k for c in checklists for k in c["checks"] if not k["passed"]]
    if d["critic"]["blocked"]:
        verdict, headline = "blocked", "The Critic blocked the final evaluation."
    elif d["critic"]["reopens"] and not d["critic"]["signoff"]:
        verdict, headline = "reopened", "The Critic sent work back for another pass."
    elif d["critic"]["signoff"]:
        verdict = "signed_off"
        headline = "The Critic signed off." + (
            (f" {len(failed)} advisory notes remain." if len(failed) != 1 else " 1 advisory note remains.")
            if failed
            else ""
        )
    else:
        verdict, headline = "pending", "The Critic has not reviewed the run yet."
    shap_total = ex.get("top3_share")
    diagnostics = {
        "shap": {
            "method": ex.get("method", "shap"),
            "features": ex["features"][:15],
            "top_feature": ex.get("top_feature"),
            "top3_share": shap_total,
            "summary": ex.get("summary"),
            "class_label": ex.get("class_label"),
            "family": ex.get("family"),
            "local": ex.get("local", []),
            "tip": plain.shap_tip(
                ex.get("top_feature"),
                (ex["features"][0]["share"] if ex["features"] else None),
                shap_total,
                None,
            ),
        },
        "curves": curves,
        "optuna": (
            {
                **{k: v for k, v in op.items() if k not in ("importance_figure", "trials")},
                "trials": op["trials"],
                "importance_figure": op["importance_figure"],
                "tip": plain.optuna_tip(op),
            }
            if op
            else None
        ),
        "critic": {
            "verdict": verdict,
            "headline": headline,
            "notes": [
                {"title": f["title"], "detail": f["detail"], "severity": f["severity"]}
                for f in crit_findings
                if not is_technical_note(f)
            ],
            "failed_checks": [
                {"title": k["title"], "detail": k["detail"], "critical": k["critical"]} for k in failed
            ],
            "reopens": d["critic"]["reopens"],
        },
    }

    # ---- audit tab ----
    audit = {
        "findings": [{**f, "technical": is_technical_note(f)} for f in d["findings"]],
        "decisions": d["decisions"],
        "leak_screen": (
            {
                "metric": leak["metric"],
                "critical_threshold": leak.get("critical_threshold"),
                "high_threshold": leak.get("high_threshold"),
                "rows": leak["rows"][:10],
            }
            if leak
            else None
        ),
        "profile": (
            {
                "n_rows": prof["n_rows"],
                "n_cols": prof["n_cols"],
                "type_counts": prof["type_counts"],
                "pct_missing_cells": prof["pct_missing_cells"],
                "columns": [
                    {
                        "name": c["name"],
                        "type": c["semantic_type"],
                        "pct_missing": c.get("pct_missing"),
                        "n_unique": c.get("n_unique"),
                        "numeric": c.get("numeric"),
                        "top_values": c.get("top_values"),
                    }
                    for c in prof["columns"]
                ],
            }
            if prof
            else None
        ),
        "excluded": d["excluded_columns"],
        "policy_excluded": d["policy_excluded"],
        "overridden": d["overridden"],
        "warnings": d["warnings"],
    }

    # ---- models tab ----
    lc = d["tuning"]["learning_curve"]
    lc_out = _last_out(outs, "learning_curve")
    diag = d["models"]["diagnostics"]
    models = {
        "metric": d["models"]["metric"],
        "metric_label": plain.metric_name(d["models"]["metric"]),
        "higher_is_better": d["models"]["higher_is_better"],
        "selected_family": d["models"]["selected_family"],
        "selection_reason": name_families(d["models"]["selection_reason"], task),
        "selected_label": family_label(d["models"]["selected_family"], task) or None,
        "rows": [
            {
                **r,
                "label": family_label(r.get("family"), task)
                + (" (tuned)" if str(r.get("ref") or "").startswith("optuna_search") else ""),
            }
            for r in d["models"]["rows"]
        ],
        "overfit": d["models"]["overfit"],
        "baseline": h.get("baseline"),
        "leaderboard_tip": plain.leaderboard_tip(
            d["models"]["rows"], d["models"]["metric"], d["models"]["selected_family"], task
        ),
        "roc": {
            "figure": diag["roc_curve"]["figure"],
            "summary": diag["roc_curve"]["summary"],
            "tip": plain.tool_summary_tip(plain.ROC_BASE, (roc or {}).get("summary")),
        }
        if "roc_curve" in diag
        else None,
        "confusion": {
            "figure": diag["confusion_matrix_cv"]["figure"],
            "summary": diag["confusion_matrix_cv"]["summary"],
            "tip": plain.tool_summary_tip(plain.CONFUSION_BASE, (cm or {}).get("summary")),
        }
        if "confusion_matrix_cv" in diag
        else None,
        "residuals": {
            "figure": diag["residuals_cv"]["figure"],
            "summary": diag["residuals_cv"]["summary"],
            "tip": plain.tool_summary_tip(plain.RESIDUALS_BASE, (resid or {}).get("summary")),
        }
        if "residuals_cv" in diag
        else None,
        "learning_curve": (
            {
                "family": lc["family"],
                "verdict": lc["verdict"],
                "still_improving": lc["still_improving"],
                "figure": lc["figure"],
                "n_train_rows": (lc_out or {}).get("n_train_rows"),
                "train_mean": (lc_out or {}).get("train_mean"),
                "cv_mean": (lc_out or {}).get("cv_mean"),
                "cv_std": (lc_out or {}).get("cv_std"),
                "metric": (lc_out or {}).get("metric"),
                "tip": plain.tool_summary_tip(plain.LEARNING_BASE, lc["verdict"]),
            }
            if lc
            else None
        ),
        "threshold": (
            {
                **{k: v for k, v in thr.items() if k not in ("figure", "output_id", "summary")},
                "summary": thr["summary"],
                "tip": plain.threshold_tip(thr),
            }
            if thr
            else None
        ),
        "calibration": (
            {**{k: v for k, v in cal.items() if k not in ("output_id",)}, "tip": plain.calibration_tip(cal)}
            if cal
            else None
        ),
        "metric_tip": plain.metric_plain(
            d["models"]["metric"],
            h.get("test_score") if h.get("test_score") is not None else h.get("cv_mean"),
            target=ds.get("target"),
            positive=positive,
            prevalence=prevalence,
        ),
    }

    # ---- code + report ----
    pipe = None if state.is_clustering else pipeline_files(run_key)
    md = service.read_run_file(run_key, "report.md")
    tips = {
        "kpi_champion": kpis["champion"]["tip"],
        "kpi_leakage": kpis["leakage"]["tip"],
        "kpi_features": kpis["features"]["tip"],
        "kpi_critic": kpis["critic"]["tip"],
        "chart_shap": diagnostics["shap"]["tip"],
        "chart_optuna": plain.optuna_tip(op),
        "chart_leaderboard": models["leaderboard_tip"],
        "chart_threshold": plain.threshold_tip(thr),
        "chart_calibration": plain.calibration_tip(cal),
        "chart_roc": plain.tool_summary_tip(plain.ROC_BASE, (roc or {}).get("summary")),
        "chart_confusion": plain.tool_summary_tip(plain.CONFUSION_BASE, (cm or {}).get("summary")),
        "chart_residuals": plain.tool_summary_tip(plain.RESIDUALS_BASE, (resid or {}).get("summary")),
        "chart_learning": plain.tool_summary_tip(plain.LEARNING_BASE, (lc or {}).get("verdict")),
        "metric": models["metric_tip"],
    }
    return {
        "run": {
            "run_key": run_key,
            "status": d["status"],
            "goal": d["goal"],
            "dataset": ds,
            "profile": st.profile,
            "mode": state.mode,
            "stop_reason": h.get("stop_reason"),
            "llm_cache": st.llm_cache,  # False: a fresh run, every agent timing is real
            "task_type": state.dataset.task_type,
            "created_at": state.created_at.isoformat(),
        },
        "headline": h,
        "kpis": kpis,
        "clustering": d["clustering"],
        "whatif": d["whatif"],
        "what_ifs": d["what_ifs"],
        # the simple view: what was left out and why, in everyday words
        "key_decisions": [
            {"column": b["column"], "by": b["by"], "reason": b["plain_reason"]} for b in blocked
        ],
        "diagnostics": diagnostics,
        "audit": audit,
        "models": models,
        "executive_summary": name_families(d["executive_summary"], task),
        "limitations": name_families(d["limitations"], task),
        "next_steps": [name_families(s, task) for s in d["next_steps"]]
        if d["next_steps"]
        else d["next_steps"],
        "pipeline": pipe,
        "report": {
            # display names only (the downloadable report.md / report.html are the files as written)
            "markdown": name_families(md.decode("utf-8"), task) if md else None,
            "has_html": d["report"].get("report.html", False),
        },
        "tips": tips,
        "downloads": d["report"],
    }


# ======================================================================================================
# generated code + bundle
# ======================================================================================================
def pipeline_files(run_key: str) -> dict[str, Any] | None:
    """``{"pipeline.py", "requirements.txt", "command", "source"}`` for the run, or ``None``.

    Uses the files the export tool wrote during the run; for a run made before that tool existed they are
    generated now from the saved run configuration (nothing is written)."""
    paths = service._paths(run_key)
    py, req = paths.dir / "export" / "pipeline.py", paths.dir / "export" / "requirements.txt"
    state = service._read_state(paths)
    cmd = f"python pipeline.py --data {state.dataset.filename}" if state else None
    if py.exists() and req.exists():
        return {
            "pipeline.py": py.read_text(encoding="utf-8"),
            "requirements.txt": req.read_text(encoding="utf-8"),
            "command": cmd,
            "source": "run",
        }
    if state is None:
        return None
    made = pipeline_from_state(state)
    if made is None:
        return None
    return {
        "pipeline.py": made[0],
        "requirements.txt": made[1],
        "command": cmd,
        "source": "generated now from the saved run",
    }


def bundle_files(run_key: str) -> dict[str, bytes]:
    """Name -> bytes for ``bundle.zip``: pipeline.py, requirements.txt, report.html, report.md, state.json,
    model_validation.html and .md (whichever exist)."""
    out: dict[str, bytes] = {}
    pipe = pipeline_files(run_key)
    if pipe:
        out["pipeline.py"] = pipe["pipeline.py"].encode("utf-8")
        out["requirements.txt"] = pipe["requirements.txt"].encode("utf-8")
    for name in ("report.html", "report.md", "state.json", "model_validation.html", "model_validation.md"):
        data = service.read_run_file(run_key, name)
        if data is not None:
            out[name] = data
    return out


def artifact_path(run_key: str, name: str) -> Path | None:
    """A file under ``artifacts/`` or ``export/`` of the run, by bare file name (no path separators)."""
    if not name or name != Path(name).name or name.startswith("."):
        return None
    base = service._paths(run_key).dir
    for sub in ("artifacts", "export"):
        p = base / sub / name
        if p.is_file():
            return p
    return None


def list_artifacts(run_key: str) -> list[dict[str, Any]]:
    base = service._paths(run_key).dir
    out = []
    for sub in ("artifacts", "export"):
        d = base / sub
        if d.is_dir():
            out += [
                {"name": p.name, "folder": sub, "bytes": p.stat().st_size}
                for p in sorted(d.iterdir())
                if p.is_file()
            ]
    return out


# ======================================================================================================
# playbooks
# ======================================================================================================
def playbooks_view(run_key: str | None = None) -> dict[str, Any]:
    """Every situational playbook (and the agents' prompt files), and for a run which ones were loaded, for
    whom and why."""
    try:
        books = validate_playbooks()
        prompts = {
            key: load_agent_prompt(key, max_candidates=MAX_CANDIDATES, max_questions=MAX_QUESTIONS)
            for key in AGENT_PROMPT_KEYS
        }
    except PlaybookError as exc:
        raise ServiceError(str(exc)) from None
    run = None
    if run_key:
        state = service._read_state(service._paths(run_key))
        if state is None:
            raise ServiceError(f"run {run_key!r} has no readable state")
        run = {
            "run_key": run_key,
            "goal": state.goal.text,
            "dataset": state.dataset.filename,
            "loaded": [p.model_dump(mode="json") for p in state.playbooks],
        }
    return {
        "playbooks": [
            {
                "name": b.name,
                "description": b.description,
                "applies_to": list(b.applies_to),
                "trigger": b.trigger.text,
                "priority": b.priority,
                "body": b.body,
            }
            for b in books
        ],
        "agents": [{"name": k, "body": v} for k, v in prompts.items()],
        "run": run,
    }


# ======================================================================================================
# datasets
# ======================================================================================================
MIN_ROWS = 50  # below this, a held-out split plus 5-fold cross-validation means nothing
MIN_CLASS_ROWS = 10
SEGMENT_GOAL = "group the rows into segments and describe each one"
PREVIEW_ROWS = 8


def _read_head(p: Path, n: int | None) -> pl.DataFrame:
    suffix = p.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return pl.read_csv(
            p, n_rows=n, infer_schema_length=2000, separator="\t" if suffix == ".tsv" else ",",
            encoding="utf8-lossy", truncate_ragged_lines=True,
        )  # fmt: skip
    if suffix in (".parquet", ".pq"):
        return pl.scan_parquet(p).head(n).collect() if n else pl.read_parquet(p)
    df = pl.read_excel(p)
    return df.head(n) if n else df


def _cell(v: Any) -> str | None:
    if v is None:
        return None
    text = str(v)
    return text if len(text) <= 40 else text[:39] + "…"


def _not_a_target(s: pl.Series, name: str, whole_file: bool) -> str | None:
    """Why this column cannot be predicted, in everyday words, or None. Counts are only trusted when ``s``
    holds every row of the file."""
    from dsagent.core.loading import infer_column_meta, infer_task_type

    meta = infer_column_meta(s.to_frame(name))[0]
    if meta.semantic_type == "id_like":
        return "looks like an ID"
    if meta.semantic_type == "text":
        return "free text"
    if meta.semantic_type == "datetime":
        return "a date"
    if not whole_file:
        return None
    present = s.drop_nulls()
    if present.n_unique() < 2:
        return "only one value"
    if present.len() < 0.5 * s.len():
        return "mostly empty"
    task = infer_task_type(s)[0]
    if task is None:
        return "too many different text values"
    if task in ("binary", "multiclass") and int(present.value_counts()["count"].min()) < MIN_CLASS_ROWS:
        return f"some outcomes have fewer than {MIN_CLASS_ROWS} rows"
    return None


def _example_goals(target: str, task: str | None) -> list[str]:
    if task == "regression":
        return [
            f"Estimate {target} for new rows and show what drives it",
            f"Predict {target} as accurately as possible",
            f"Which factors matter most for {target}?",
        ]
    return [
        f"Predict {target} and tell me what drives it",
        f"Predict {target} with recall of at least 70%",
        f"Which factors matter most for {target}?",
    ]


def inspect_dataset(path: str | Path, goal_text: str | None = None) -> dict[str, Any]:
    """What the setup screen shows a PERSON after an upload: columns, row count, the first rows, plausible
    targets with example goals, and the problems that would stop a run. None of this reaches an agent."""
    from dsagent.core.context import ToolContext
    from dsagent.tools.profiling import SuggestTargetsInput, suggest_targets

    prev = service.dataset_columns(path)
    p = Path(path)
    suffix = p.suffix.lower()
    n_rows: int | None = None
    try:
        if suffix in (".csv", ".tsv"):
            lazy = pl.scan_csv(
                p, separator="\t" if suffix == ".tsv" else ",", encoding="utf8-lossy",
                truncate_ragged_lines=True, infer_schema=False,
            )  # fmt: skip
            n_rows = int(lazy.select(pl.len()).collect().item())
        elif suffix in (".parquet", ".pq"):
            n_rows = int(pl.scan_parquet(p).select(pl.len()).collect().item())
        else:
            n_rows = prev.n_rows_read
    except Exception:  # noqa: BLE001
        n_rows = prev.n_rows_read
    suggestions: list[dict[str, Any]] = []
    unusable: dict[str, str] = {}
    preview: list[list[str | None]] = []
    try:
        sample = _read_head(p, 5000)
        preview = [[_cell(v) for v in row] for row in sample.head(PREVIEW_ROWS).rows()]
        whole = n_rows is not None and n_rows <= sample.height
        for name in sample.columns:
            why = _not_a_target(sample[name], name, whole)
            if why:
                unusable[name] = why
        if sample.height:
            out = suggest_targets(
                ToolContext.from_frame(sample, scope="pre_split"),
                SuggestTargetsInput(goal_text=goal_text, top_n=20),
            )
            suggestions = [
                {"column": c.column, "task_type": c.task_type, "reasons": c.reasons}
                for c in out.candidates
                if c.column not in unusable
            ][:5]
    except Exception:  # noqa: BLE001 - the preview and suggestions are conveniences
        logger.exception("dataset preview failed")
    names = [c.name for c in prev.columns]
    problems: list[str] = []
    if not n_rows:
        problems.append("This file has column names but no rows of data.")
    elif n_rows < MIN_ROWS:
        problems.append(
            f"This file has only {n_rows} rows. At least {MIN_ROWS} are needed to train a model and test it "
            "honestly; a few hundred or more works much better."
        )
    if len(names) < 2:
        problems.append(
            "This file has only one column. A model needs the column you want to predict and at least one "
            "other column to predict it from. If the file has several, check the separator (CSV uses commas)."
        )
    elif n_rows and all(n in unusable for n in names):
        problems.append(
            "No column can be predicted: every column is an ID, free text, a date, empty or has a single value."
        )
    top = suggestions[0] if suggestions else None
    examples = (
        [{"text": g, "target": top["column"]} for g in _example_goals(top["column"], top["task_type"])]
        if top
        else []
    )
    if len(names) >= 2:  # no target: group the rows instead
        examples.append({"text": SEGMENT_GOAL, "target": None, "task": "clustering"})
    clustering_problems = [p for p in problems if "no rows of data" in p or "only " in p and " rows" in p]
    if len(names) < 2:
        clustering_problems.append("Grouping rows needs at least two columns.")
    return {
        "filename": p.name,
        "n_rows": n_rows,
        "n_columns": prev.n_columns,
        "columns": [c.model_dump() for c in prev.columns],
        "preview": preview,
        "suggested_targets": suggestions,
        "unusable_targets": unusable,
        "example_goals": examples,
        "problems": problems,
        "clustering_problems": clustering_problems,
    }


# ======================================================================================================
# evaluation
# ======================================================================================================
COMPARE_ROWS: list[tuple[str, str, str, bool]] = [
    # (profile field, label, unit, higher is better)
    ("detection_recall", "Planted problems detected", "pct", True),
    ("leaks_excluded_rate", "Leaky columns excluded", "pct", True),
    ("decision_accuracy", "Decisions correct", "pct", True),
    ("critical_false_alarms_on_clean", "False alarms on clean data", "int", False),
    ("verify_pass_rate", "Numbers traced to tools", "pct", True),
    ("report_render_rate", "Reports rendered", "pct", True),
    ("signoff_rate", "Critic sign-off rate", "pct", True),
    ("within_noise_rate", "Held-out score within CV noise", "pct", True),
    ("tool_error_rate", "Tool error rate", "pct", False),
    ("cost_usd_per_run", "Cost per run (USD)", "usd", False),
    ("seconds_per_run", "Seconds per run", "sec", False),
]


def eval_detail(eval_id: str) -> dict[str, Any]:
    sc = service.load_eval(eval_id)
    return {**sc, "run_keys": service.eval_run_keys(eval_id)}


def autopilot_comparison() -> dict[str, Any]:
    """The table behind docs/AUTOPILOT_VS_AGENTS.md, as written by ``scripts/compare_autopilot.py``.
    Empty when it has not been built."""
    path = service.evals_root() / "autopilot_vs_agents.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        logger.warning("%s is not valid JSON", path)
        return {}


def eval_compare(a: str, b: str, profile: str | None = None) -> dict[str, Any]:
    """Side-by-side of one profile's numbers in two evals (default: the headline profile of ``b``)."""
    sa, sb = service.load_eval(a), service.load_eval(b)
    prof = profile or (sb.get("headline") or {}).get("profile") or next(iter(sb.get("profiles", {})), None)
    pa, pb = (sa.get("profiles") or {}).get(prof), (sb.get("profiles") or {}).get(prof)
    if pa is None or pb is None:
        raise ServiceError(f"profile {prof!r} is not in both evals")
    rows = []
    for key, label, unit, hib in COMPARE_ROWS:
        va, vb = pa.get(key), pb.get(key)
        better = None
        if va is not None and vb is not None and va != vb:
            better = "b" if (vb > va) == hib else "a"
        rows.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "higher_is_better": hib,
                "a": va,
                "b": vb,
                "better": better,
            }
        )
    return {
        "profile": prof,
        "a": {
            "eval_id": a,
            "n_runs": pa.get("n_runs"),
            "headline": (sa.get("headline") or {}).get("lines", []),
        },
        "b": {
            "eval_id": b,
            "n_runs": pb.get("n_runs"),
            "headline": (sb.get("headline") or {}).get("lines", []),
        },
        "rows": rows,
    }
