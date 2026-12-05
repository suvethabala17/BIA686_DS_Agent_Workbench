"""The clustering path (Phase 9): what the Model Builder, Explainer, Critic and Principal do when there is no
target.

- ``run_cluster_step`` (Model Builder, clustering allowlist): code runs preprocessing, the k = 2..10 comparison,
  the recommendation rule, the chosen clustering, an HDBSCAN cross-check, profiles, the 2D view and the charts,
  and saves the model. The number of clusters is ``recommend_k``'s, never the LLM's: the agent only interprets.
- ``run_segment_step`` (Explainer): names every segment in plain language from the profiles; numbers only as
  placeholders. When the rule found no meaningful clusters, there are no segments to name.
- ``run_cluster_critique`` (Critic): number verification plus the clustering checklist, then the usual verdict.
- ``cluster_facts`` / ``cluster_fallback_narrative`` / ``cluster_narrative_task`` (Principal): the report text.

There is no held-out split: with no target there is nothing to score on unseen answers. Stability under
resampling is the check that the groups are not an accident of this sample.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dsagent.agents.auditor import evidence_problems, prose_problems
from dsagent.agents.common import (
    NUMBER_RULES,
    FindingDraft,
    add_findings,
    call_tool,
    finding_problems,
    load_tool_output,
    run_names,
)
from dsagent.agents.runtime import AgentRuntime, AgentSpec, Submission, TurnResult, compact_result
from dsagent.core.context import ToolContext
from dsagent.core.plan import CRITIC, EXPLAINER, MODEL_BUILDER
from dsagent.core.refs import RefResolver, find_bare_numbers
from dsagent.core.state import ClusteringResult, EvidenceRef, PlanStep, RunState, RunWarning, SegmentName
from dsagent.tools.clustering import PREPROCESSING_TEXT

logger = logging.getLogger("dsagent.agents.clustering")

CLUSTER_TOOLS: tuple[str, ...] = (
    "cluster_preprocess",
    "choose_k",
    "recommend_k",
    "cluster_kmeans",
    "cluster_gmm",
    "cluster_hdbscan",
    "cluster_profiles",
    "embedding_2d",
    "k_selection_chart",
    "cluster_scatter",
    "profile_heatmap",
    "save_cluster_model",
)

CLUSTER_SYSTEM_PROMPT = f"""You are the Model Builder of a data-science workbench, on a CLUSTERING run: there is \
no target; the aim is to find groups of similar rows. The system has already run the standard tools (all \
calculations are done by tools) and shows you their results with their output ids. The number of clusters is \
decided by the rule in recommend_k, never by you. If the rule says there are no meaningful clusters, say so \
plainly and do not describe groups. You interpret the results and write findings; call the submit tool.

{NUMBER_RULES}"""

CLUSTER_SPEC = AgentSpec(name=MODEL_BUILDER, allowed_tools=CLUSTER_TOOLS, system_prompt=CLUSTER_SYSTEM_PROMPT)

CLUSTER_TASK = """STEP cluster. Results of the standard clustering battery are below. Call submit_clustering with \
2-4 findings: the verdict of the rule (cite recommend_k, e.g. its reason field), how stable and well separated \
the groups are compared with structure-free data, and any caveat (overlap, a very large cluster, whether HDBSCAN \
agrees)."""

NO_STRUCTURE_TASK = """STEP cluster. The rule found NO meaningful clusters (results below). Call \
submit_clustering with 1-3 findings saying so plainly (cite recommend_k, e.g. its reason field) and what that \
means: treat the customers / rows as one group rather than inventing segments."""

EXPLAIN_SYSTEM_PROMPT = f"""You are the Explainer of a data-science workbench, on a CLUSTERING run. For each \
segment give a short plain-language name a business reader understands (no digits, no jargon, no "cluster") and \
one or two sentences saying what sets it apart from the average, using only the profile you are shown. Numbers \
only as placeholders; shares are fractions, so add |pct. Do not claim causes or intentions the data does not \
show.

{NUMBER_RULES}"""

SEGMENT_SPEC = AgentSpec(name=EXPLAINER, allowed_tools=(), system_prompt=EXPLAIN_SYSTEM_PROMPT)


class ClusterReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[FindingDraft] = Field(min_length=1, max_length=5)


SEGMENT_TEXT_LIMIT = 600


class SegmentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster: int = Field(description="The cluster number from the profile.")
    name: str = Field(max_length=60, description="Plain-language name, no digits.")
    description: str = Field(
        max_length=SEGMENT_TEXT_LIMIT, description="1-2 sentences. Numbers only as {{ref:...}} placeholders."
    )
    evidence: list[EvidenceRef] = Field(min_length=1, description="(output_id, field) pairs of the profile.")


class SegmentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segments: list[SegmentDraft] = Field(default_factory=list, max_length=10)
    findings: list[FindingDraft] = Field(min_length=1, max_length=4)


# ======================================================================================================
# the cluster step
# ======================================================================================================
def _extra(ctx: ToolContext, state: RunState, name: str, **kw: Any):
    """An optional tool: a failure is recorded as a warning and does not stop the run."""
    try:
        return call_tool(ctx, CLUSTER_SPEC, name, **kw)
    except Exception as exc:  # noqa: BLE001
        logger.exception("%s failed", name)
        state.warnings.append(
            RunWarning(code="CLUSTER_EXTRA_FAILED", message=f"{name} failed: {exc}"[:300], source=name)
        )
        return None


def run_cluster_battery(ctx: ToolContext, state: RunState) -> list[Any]:
    """Preprocess, compare k, apply the rule, fit and profile the chosen clustering. Records
    ``state.clustering`` (copied from the tools) and returns the outputs the agent interprets."""
    prep = call_tool(ctx, CLUSTER_SPEC, "cluster_preprocess")
    scores = call_tool(ctx, CLUSTER_SPEC, "choose_k")
    rec = call_tool(ctx, CLUSTER_SPEC, "recommend_k", choose_k_ref=scores.output_id)
    result = ClusteringResult(
        meaningful=rec.meaningful,
        k=rec.k,
        algorithm=rec.algorithm,
        choose_k_output_id=scores.output_id,
        recommend_output_id=rec.output_id,
        preprocess_output_id=prep.output_id,
    )
    outs: list[Any] = [prep, rec, scores]
    _extra(ctx, state, "k_selection_chart", choose_k_ref=scores.output_id, recommend_ref=rec.output_id)
    if rec.meaningful:
        fit = call_tool(ctx, CLUSTER_SPEC, f"cluster_{rec.algorithm}", k=rec.k)
        prof = call_tool(ctx, CLUSTER_SPEC, "cluster_profiles", labels_ref=fit.output_id)
        result.profile_output_id = prof.output_id
        outs += [fit, prof]
        hdb = _extra(ctx, state, "cluster_hdbscan", compare_ref=fit.output_id)
        _extra(ctx, state, "profile_heatmap", profile_ref=prof.output_id)
        emb = _extra(ctx, state, "embedding_2d", labels_ref=fit.output_id)
    else:
        hdb = _extra(ctx, state, "cluster_hdbscan")
        emb = _extra(ctx, state, "embedding_2d")
    if hdb is not None:
        result.hdbscan_output_id = hdb.output_id
        outs.append(hdb)
    if emb is not None:
        _extra(ctx, state, "cluster_scatter", embedding_ref=emb.output_id)
    state.clustering = result
    if rec.meaningful:
        _extra(ctx, state, "save_cluster_model", recommend_ref=rec.output_id)
    return outs


def run_cluster_step(runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext) -> TurnResult:
    if ctx.paths is None:
        raise ValueError("Clustering needs a persisted run.")
    state.segments = []  # a reopened step starts from a clean slate
    outs = run_cluster_battery(ctx, state)
    assert state.clustering is not None
    resolver = RefResolver(ctx.paths, state)
    rec_id = state.clustering.recommend_output_id

    def validate(rep: ClusterReport) -> list[str]:
        problems = finding_problems(rep.findings, state, resolver, run_names(state, ctx), ("model",))
        if not any(e.output_id == rec_id for f in rep.findings for e in f.evidence):
            problems.append(f"one finding must report the rule's verdict with {rec_id} as evidence")
        return problems

    task = CLUSTER_TASK if state.clustering.meaningful else NO_STRUCTURE_TASK
    shown = [o for o in outs if type(o).__name__ != "ChooseKOutput"]
    scores = next(o for o in outs if type(o).__name__ == "ChooseKOutput")
    table = [
        {
            "k": r.k,
            "silhouette": round(r.silhouette, 3),
            "null": round(r.null_silhouette, 3),
            "stability": round(r.stability, 2),
        }
        for r in scores.rows
    ]
    task += (
        f"\nGoal: {state.goal.text}\nResults:\n"
        + "\n".join(compact_result(o, max_chars=1500) for o in shown)
        + f"\nchoose_k {scores.output_id} rows[k=<k>].<field>: {json.dumps(table, separators=(',', ':'))}"
    )
    res = runtime.run_turn(
        CLUSTER_SPEC,
        step=step.id,
        task=task,
        ctx=ctx,
        submission=Submission(
            name="submit_clustering",
            model=ClusterReport,
            description="Submit the clustering findings. Call once.",
            validate=validate,
        ),
        tools=(),
    )
    if res.ok:
        add_findings(state, MODEL_BUILDER, res.submitted.findings, "model")
    return res


# ======================================================================================================
# naming the segments
# ======================================================================================================
def profile_of(ctx: ToolContext, state: RunState) -> dict[str, Any] | None:
    if state.clustering is None or state.clustering.profile_output_id is None:
        return None
    return load_tool_output(ctx, state.clustering.profile_output_id)


def category_values(profile: dict[str, Any] | None) -> list[str]:
    """Category values of the profile: names a segment description may mention even when they contain digits."""
    if not profile:
        return []
    return list({str(r["value"]) for c in profile["clusters"] for r in c["categories"]})


def _segment_task(state: RunState, ctx: ToolContext) -> str:
    res = state.clustering
    assert res is not None
    profile = profile_of(ctx, state)
    if profile is None:
        rec = load_tool_output(ctx, res.recommend_output_id)
        return (
            f"STEP explain. Goal: {state.goal.text}. The rule found NO meaningful clusters "
            f"({res.recommend_output_id}.reason: {rec['reason']}). Call submit_explanation with segments: [] and "
            "1-2 findings explaining to a business reader what that means and what they could try instead."
        )
    rows = []
    for c in profile["clusters"]:
        rows.append(
            {
                "cluster": c["cluster"],
                "size": c["size"],
                "share": round(c["share"], 4),
                "distinguishing": [
                    {
                        "i": i,
                        "column": d["column"],
                        "direction": d["direction"],
                        **({"value": d["value"]} if d["value"] else {}),
                        "cluster_value": round(d["cluster_value"], 3),
                        "overall_value": round(d["overall_value"], 3),
                    }
                    for i, d in enumerate(c["distinguishing"])
                ],
            }
        )
    oid = res.profile_output_id
    return (
        f"STEP explain. Goal: {state.goal.text}. Profiles ({oid}); cite as "
        f"{{{{ref:{oid}.clusters[cluster=1].share|pct}}}} or "
        f"{{{{ref:{oid}.clusters[cluster=1].distinguishing[0].cluster_value|round2}}}} (for a category value "
        "that field is a share: use |pct).\n"
        f"{json.dumps(rows, separators=(',', ':'), ensure_ascii=False)}\n"
        "Call submit_explanation with one entry in segments for EVERY cluster and 1-2 findings (what the "
        "segmentation shows overall and how it could be used)."
    )


def segment_problems(
    rep: SegmentReport, state: RunState, ctx: ToolContext, resolver: RefResolver
) -> list[str]:
    profile = profile_of(ctx, state)
    names = run_names(state, ctx) + category_values(profile)
    problems = finding_problems(rep.findings, state, resolver, names, ("explain",))
    want = sorted(c["cluster"] for c in profile["clusters"]) if profile else []
    got = sorted(s.cluster for s in rep.segments)
    if got != want:
        problems.append(
            f"segments must describe each cluster exactly once: expected {want}, got {got}"
            if want
            else "no meaningful clusters were found: segments must be empty"
        )
    labels = [s.name.strip().lower() for s in rep.segments]
    if len(set(labels)) != len(labels):
        problems.append("segment names must be different from each other")
    for s in rep.segments:
        tag = f"segment {s.cluster}"
        if not s.name.strip():
            problems.append(f"{tag}: the name is empty")
        if "{{" in s.name or find_bare_numbers(s.name, names):
            problems.append(f"{tag}: the name must be words only (no digits, no placeholders)")
        problems += prose_problems(s.description, f"{tag} description", resolver, names)
        if "{{ref:" not in s.description:
            problems.append(f"{tag}: the description must cite at least one profile value as a placeholder")
        problems += evidence_problems(s.evidence, resolver, tag)
    return problems


def run_segment_step(runtime: AgentRuntime, state: RunState, step: PlanStep, ctx: ToolContext) -> TurnResult:
    if ctx.paths is None or state.clustering is None:
        raise ValueError("The clustering step must finish before the segments are explained.")
    resolver = RefResolver(ctx.paths, state)
    res = runtime.run_turn(
        SEGMENT_SPEC,
        step=step.id,
        task=_segment_task(state, ctx),
        ctx=ctx,
        submission=Submission(
            name="submit_explanation",
            model=SegmentReport,
            description="Submit the segment names and findings. Call once.",
            validate=lambda rep: segment_problems(rep, state, ctx, resolver),
        ),
        tools=(),
    )
    if res.ok:
        apply_segments(ctx, state, res.submitted)
    return res


def apply_segments(ctx: ToolContext, state: RunState, rep: SegmentReport) -> None:
    state.segments = [
        SegmentName(cluster=s.cluster, name=s.name.strip(), description=s.description, evidence=s.evidence)
        for s in sorted(rep.segments, key=lambda s: s.cluster)
    ]
    add_findings(state, EXPLAINER, rep.findings, "explain")
    if state.segments and ctx.paths is not None:
        from dsagent.tools.scoring import MODEL_DIR, ScoringError, name_segments

        try:
            name_segments(ctx.paths.dir / MODEL_DIR, {s.cluster: s.name for s in state.segments})
        except ScoringError:
            logger.warning("no saved clustering model to name")


# ======================================================================================================
# critic
# ======================================================================================================
CRITIC_SYSTEM_PROMPT = f"""You are the Critic of a data-science workbench: an adversarial reviewer of a \
CLUSTERING run. Two deterministic checklists (number verification and the clustering checklist: scaling, \
identifiers left out, k chosen by the rule, stability, structure versus noise, no giant cluster) have already \
been run by tools; you interpret them and decide. You never calculate anything.

Verdicts: "sign_off" when the work is sound (never allowed while a CRITICAL check failed); "reopen" to send the \
cluster or explain step back with a reason; "block" when a critical check failed and cannot be fixed. Finding no \
meaningful clusters is a valid, sound result when the checks pass. A failing non-critical check is a caveat. \
Write 1-3 findings. Cite ONLY these fields of a checklist output: summary, passed, n_failed, n_failed_critical, \
checks[id=<check id>].detail.

{NUMBER_RULES}"""

CLUSTER_CRITIC_SPEC = AgentSpec(
    name=CRITIC, allowed_tools=("verify_numbers", "cluster_checklist"), system_prompt=CRITIC_SYSTEM_PROMPT
)


def cluster_checklists(ctx: ToolContext) -> dict[str, tuple[str, dict[str, Any]]]:
    out = {}
    for name in ("verify_numbers", "cluster_checklist"):
        o = call_tool(ctx, CLUSTER_CRITIC_SPEC, name)
        out[name] = (o.output_id or "", load_tool_output(ctx, o.output_id or ""))
    return out


def cluster_critic_task(state: RunState, results: dict[str, tuple[str, dict[str, Any]]]) -> str:
    compact = {
        name: {
            "output_id": oid,
            "summary": o["summary"],
            "failed": [
                {"id": c["id"], "critical": c["critical"], "detail": c["detail"][:300]}
                for c in o["checks"]
                if not c["passed"]
            ],
            "passed_ids": [c["id"] for c in o["checks"] if c["passed"]],
        }
        for name, (oid, o) in results.items()
    }
    res = state.clustering
    verdict = f"{res.k} segments" if res and res.meaningful else "no meaningful clusters"
    return (
        f"STEP critique. Goal: {state.goal.text}. Result: {verdict}. Excluded columns: "
        f"{state.excluded_columns() or 'none'}. Reopens used: {len(state.reopens)} of "
        f"{state.limits.agents.max_reopens}. No held-out split exists: there is no target.\n"
        f"Checklist results: {json.dumps(compact, separators=(',', ':'), ensure_ascii=False)}\n"
        "Decide with submit_critique."
    )


# ======================================================================================================
# the report text (Principal)
# ======================================================================================================
def cluster_facts(state: RunState, ctx: ToolContext) -> list[tuple[str, str, Any]]:
    """(label, placeholder, value) for what the summary of a clustering run may cite."""
    res = state.clustering
    if res is None:
        return []
    facts: list[tuple[str, str, Any]] = []

    def add(label: str, oid: str, path: str, fmt: str | None, value: Any) -> None:
        facts.append((label, "{{ref:" + f"{oid}.{path}" + (f"|{fmt}" if fmt else "") + "}}", value))

    rec = load_tool_output(ctx, res.recommend_output_id)
    scores = load_tool_output(ctx, res.choose_k_output_id)
    rid, sid = res.recommend_output_id, res.choose_k_output_id
    add("verdict of the rule", rid, "verdict", None, rec["verdict"])
    add("rows used", sid, "n_rows", None, scores["n_rows"])
    if res.meaningful:
        add("number of segments", rid, "k", None, rec["k"])
        add("method", rid, "algorithm_name", None, rec["algorithm_name"])
        add("silhouette (separation)", rid, "silhouette", "round2", round(rec["silhouette"], 2))
        add(
            "silhouette of structure-free data",
            rid,
            "null_silhouette",
            "round2",
            round(rec["null_silhouette"], 2),
        )
        add(
            "stability under resampling (one is perfect)",
            rid,
            "stability",
            "round2",
            round(rec["stability"], 2),
        )
        profile = profile_of(ctx, state)
        names = {s.cluster: s.name for s in state.segments}
        for c in (profile or {}).get("clusters", []):
            n = c["cluster"]
            add(f"share of rows in '{names.get(n, f'segment {n}')}' (use |pct)", res.profile_output_id,
                f"clusters[cluster={n}].share", "pct", round(c["share"], 4))  # fmt: skip
    else:
        add("why", rid, "reason", None, rec["reason"])
        add("best stability found", rid, "best_stability_any", "round2", round(rec["best_stability_any"], 2))
        add(
            "best margin over structure-free data",
            rid,
            "best_excess_any",
            "round2",
            round(rec["best_excess_any"], 2),
        )
    return facts


_UNAPPLIED = re.compile(
    r"\b(winsori[sz]\w*|clipp\w+|capp(?:ed|ing)|trimm\w+|remov\w+ (?:the )?outliers)", re.I
)


def unapplied_treatment_problems(text: str, where: str) -> list[str]:
    """Reject prose that names a treatment the clustering preprocessing does not have."""
    found = sorted({m.group(0).lower() for m in _UNAPPLIED.finditer(text)})
    if not found:
        return []
    return [f"{where}: do not mention {', '.join(found)}. {PREPROCESSING_TEXT}"]


def cluster_narrative_task(state: RunState, ctx: ToolContext, decisions: str) -> str:
    lines = "\n".join(
        f"- {label}: {ph}   (currently: {value})" for label, ph, value in cluster_facts(state, ctx)
    )
    segments = "; ".join(s.name for s in state.segments) or "none"
    return (
        f"Write the executive summary of a CLUSTERING report. Goal: {state.goal.text}. Segment names: {segments}. "
        f"Columns left out: {state.excluded_columns() or 'none'}. Critic sign-off: {state.critic_signoff}.\n"
        f"Decisions recorded:\n{decisions}\n"
        f"Facts you may cite (copy the placeholder exactly; code fills the value):\n{lines}\n"
        "Cover: whether meaningful segments exist, what they are, how trustworthy they are (stability, comparison "
        "with structure-free data) and what was left out. There is no target and no held-out test set; do not "
        "speak of predictions or accuracy. Put caveats in `limitations` and 1-3 suggestions in `next_steps`. "
        f"{PREPROCESSING_TEXT} "
        "Submit with submit_report_text."
    )


def cluster_fallback_summary(state: RunState, ctx: ToolContext) -> str:
    """Deterministic executive summary (placeholders only)."""
    f = {label: ph for label, ph, _ in cluster_facts(state, ctx)}
    res = state.clustering
    if res is None:
        return "The run finished; see the sections below for the results."
    if not res.meaningful:
        return (
            f"We looked for groups of similar rows and found {f['verdict of the rule']}. {f['why']} "
            "Splitting this data into segments would invent differences that are not there."
        )
    names = "; ".join(s.name for s in state.segments)
    return (
        f"The data splits into {f['number of segments']} segments ({f['method']})"
        + (f": {names}. " if names else ". ")
        + f"Their separation (silhouette) is {f['silhouette (separation)']}, against "
        f"{f['silhouette of structure-free data']} for data with no structure, and their stability when the data is "
        f"resampled is {f['stability under resampling (one is perfect)']}."
    )
