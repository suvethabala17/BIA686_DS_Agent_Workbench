"""Critic tools: deterministic checklists over a run's RunState and saved tool outputs. No LLM.

- ``verify_numbers``: every finding / decision / plan rationale resolves through ``resolve_refs`` semantics
  (placeholders point at real, successful tool outputs; evidence references exist) and no LLM prose contains a
  bare number.
- ``leakage_checklist``: no excluded column is read by the final FeatureSpec; every critical leakage finding is
  excluded; every column the leakage TOOLS flagged as critical (``tools.policy.mandatory_exclusions``, computed
  from tool outputs, not from LLM severities) is excluded; the held-out test split was never read before the final evaluation (checked from
  ``state.tool_calls``, the ``final_eval_done`` flag and the test file's hash).
- ``methodology_checklist``: baseline beaten by more than one standard error, CV on train only on shared folds,
  tuning budget respected, overfit severity reported, metric matches the task, the one-standard-error selection
  rule followed, a non-baseline FeatureSpec only when it beat the baseline by more than one SE, and every
  user-stated target (recall / precision / F1 parsed from the goal) met or explicitly reported as unmet, read from
  ``threshold_analysis`` on the selected model (``goal_target_status``).

Each check says whether it ``passed``, whether it is ``critical`` (a failed critical check blocks the final
evaluation) and WHY, in text built here from computed values. The Critic agent interprets these results; it
never computes them.
"""

from __future__ import annotations

import hashlib
import math
from typing import Literal

from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.metrics import get_metric
from dsagent.core.outputs import ToolInput, ToolOutput, load_output, tool
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefError, RefResolver, find_bare_numbers
from dsagent.core.state import Experiment, RunState
from dsagent.tools.clustering import GIANT_CLUSTER_SHARE, MIN_EXCESS, STABILITY_THRESHOLD, pick_clustering
from dsagent.tools.common import Row
from dsagent.tools.features import FeatureSpec, FeatureSpecError, spec_input_columns, with_exclusions
from dsagent.tools.modeling import COMPLEXITY
from dsagent.tools.policy import mandatory_exclusions

MAX_PROBLEMS = 20


class Check(Row):
    id: str
    title: str
    passed: bool
    critical: bool  # a failed critical check blocks the final evaluation
    detail: str  # why, with the numbers computed by this tool


class ChecklistOutput(ToolOutput):
    checks: list[Check]
    n_checks: int
    n_failed: int
    n_failed_critical: int
    passed: bool  # no critical check failed


def _finish(name: str, checks: list[Check]) -> dict:
    failed = [c for c in checks if not c.passed]
    crit = [c for c in failed if c.critical]
    if not failed:
        summary = f"{name}: all {len(checks)} checks passed."
    else:
        summary = (
            f"{name}: {len(failed)} of {len(checks)} checks failed ({len(crit)} critical): "
            + ", ".join(c.id for c in failed)
            + "."
        )
    return {
        "summary": summary,
        "checks": checks,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "n_failed_critical": len(crit),
        "passed": not crit,
    }


def _need_run(ctx: ToolContext, tool_name: str) -> tuple[RunState, RefResolver]:
    if ctx.state is None or ctx.paths is None:
        raise RuntimeError(f"{tool_name} needs a persisted run (ToolContext.from_run).")
    return ctx.state, RefResolver(ctx.paths, ctx.state)


def known_names(ctx: ToolContext) -> list[str]:
    """Names that may appear in prose even when they contain digits (see ``names_for_run``)."""
    if ctx.state is None or ctx.paths is None:
        return [c.name for c in ctx.columns] if ctx.columns else []
    return names_for_run(ctx.state, ctx.paths)


def names_for_run(state: RunState, paths: RunPaths) -> list[str]:
    """Names that may appear in prose even when they contain digits: dataset columns plus the feature names
    seen in ``build_pipeline`` / ``shap_global`` outputs of this run."""
    names: list[str] = [c.name for c in state.dataset.columns]
    for rec in state.tool_calls:  # category values may be quoted in segment descriptions, even with digits
        if rec.ok and rec.tool == "cluster_profiles":
            try:
                prof = load_output(paths, rec.output_id).get("output") or {}
            except FileNotFoundError:
                continue
            names += [str(r["value"]) for c in prof.get("clusters", []) for r in c["categories"]]
    names += [s.name for s in state.segments]
    for rec in state.tool_calls:
        if not rec.ok or rec.tool not in ("build_pipeline", "shap_global"):
            continue
        try:
            out = load_output(paths, rec.output_id).get("output") or {}
        except FileNotFoundError:
            continue
        if rec.tool == "build_pipeline":
            names += [str(n) for n in out.get("feature_names", [])]
        else:
            names += [str(r.get("feature")) for r in out.get("features", [])]
    return list(dict.fromkeys(n for n in names if n))


# ======================================================================================================
# verify_numbers
# ======================================================================================================
class VerifyNumbersInput(ToolInput):
    include_plan_text: bool = Field(True, description="Also check the Principal's step rationales.")


class VerifyNumbersOutput(ChecklistOutput):
    n_texts_checked: int
    n_evidence_checked: int
    problems: list[str]  # first problems found, "<where>: <what>"


@tool()
def verify_numbers(ctx: ToolContext, inp: VerifyNumbersInput) -> VerifyNumbersOutput:
    """Check that every number in agent prose traces to a tool output.

    Each finding title/detail and each decision rationale must resolve through ``resolve_refs`` (placeholders
    point at a real successful tool output and field) and contain no bare number; every evidence reference must
    exist. Column and feature names are allowed as plain text.
    """
    state, resolver = _need_run(ctx, "verify_numbers")
    names = known_names(ctx)
    problems: list[str] = []
    n_text = n_ev = 0

    def text(where: str, value: str) -> list[str]:
        nonlocal n_text
        n_text += 1
        out = [f"{where}: {p}" for p in resolver.check(value)]
        bare = find_bare_numbers(value, names)
        if bare:
            out.append(f"{where}: bare number(s) {bare[:3]} in prose")
        return out

    def evidence(where: str, refs) -> list[str]:
        nonlocal n_ev
        out = []
        for ev in refs:
            n_ev += 1
            try:
                resolver.value(ev, scalar=False)
            except RefError as exc:
                out.append(f"{where} evidence: {exc}")
        return out

    unresolved: list[str] = []
    bare_numbers: list[str] = []
    bad_evidence: list[str] = []
    for f in state.findings:
        for label, value in (("title", f.title), ("detail", f.detail)):
            for p in text(f"{f.id} {label}", value):
                (bare_numbers if "bare number" in p else unresolved).append(p)
        bad_evidence += evidence(f.id, f.evidence)
    for d in state.decisions:
        if d.agent != "user":  # a reviewer's typed reason is their own words, not LLM prose
            for p in text(f"{d.id} rationale", d.rationale):
                (bare_numbers if "bare number" in p else unresolved).append(p)
        bad_evidence += evidence(d.id, d.evidence)
    for seg in state.segments:
        for label, value in (("name", seg.name), ("description", seg.description)):
            for p in text(f"segment {seg.cluster} {label}", value):
                (bare_numbers if "bare number" in p else unresolved).append(p)
        bad_evidence += evidence(f"segment {seg.cluster}", seg.evidence)
    plan_problems: list[str] = []
    if inp.include_plan_text and state.plan is not None:
        for s in state.plan.steps:
            if s.rationale:
                plan_problems += text(f"plan step {s.id} rationale", s.rationale)
    problems = (unresolved + bare_numbers + bad_evidence + plan_problems)[:MAX_PROBLEMS]

    checks = [
        Check(
            id="refs_resolve",
            title="Every reference placeholder resolves to a saved tool output",
            passed=not unresolved,
            critical=True,
            detail=(
                f"All placeholders in {n_text} text(s) resolve."
                if not unresolved
                else f"{len(unresolved)} unresolved: " + "; ".join(unresolved[:3])
            ),
        ),
        Check(
            id="no_bare_numbers",
            title="No bare numbers in LLM prose (findings and decisions)",
            passed=not bare_numbers,
            critical=True,
            detail=(
                "No bare numbers found."
                if not bare_numbers
                else f"{len(bare_numbers)} text(s) contain bare numbers: " + "; ".join(bare_numbers[:3])
            ),
        ),
        Check(
            id="evidence_exists",
            title="Every evidence reference points at a real tool output field",
            passed=not bad_evidence,
            critical=True,
            detail=(
                f"All {n_ev} evidence reference(s) exist."
                if not bad_evidence
                else f"{len(bad_evidence)} broken: " + "; ".join(bad_evidence[:3])
            ),
        ),
        Check(
            id="plan_text_clean",
            title="The Principal's step rationales contain no bare numbers",
            passed=not plan_problems,
            critical=False,
            detail="Clean." if not plan_problems else "; ".join(plan_problems[:3]),
        ),
    ]
    return VerifyNumbersOutput(
        **_finish("Number verification", checks),
        n_texts_checked=n_text,
        n_evidence_checked=n_ev,
        problems=problems,
    )


# ======================================================================================================
# leakage_checklist
# ======================================================================================================
class LeakageChecklistInput(ToolInput):
    stage: Literal["before_final", "after_final"] = Field(
        "before_final",
        description="before_final (the Critic's run): the held-out split must be untouched. after_final: it "
        "must have been read exactly once.",
    )


class LeakageChecklistOutput(ChecklistOutput):
    excluded_columns: list[str]
    spec_reads: list[str]  # raw columns the final FeatureSpec reads
    mandatory_columns: list[str] = []  # flagged critical by the leakage TOOLS (not by LLM findings)
    overridden_columns: list[str] = []  # of those, kept by an explicit override_keep decision


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def final_spec(state: RunState) -> FeatureSpec | None:
    return FeatureSpec.model_validate(state.feature_spec) if state.feature_spec is not None else None


@tool()
def leakage_checklist(ctx: ToolContext, inp: LeakageChecklistInput) -> LeakageChecklistOutput:
    """Leakage checks: excluded columns vs the final FeatureSpec, critical leakage findings, test-split reads.

    The held-out test split is checked three ways: the recorded ``final_holdout_evaluation`` calls in
    ``state.tool_calls``, the persisted ``final_eval_done`` flag, and the test file's sha256 against the hash
    recorded when the split was made.
    """
    state, _ = _need_run(ctx, "leakage_checklist")
    assert ctx.paths is not None
    excluded = state.excluded_columns()
    target = state.dataset.target
    checks: list[Check] = []

    # 1. the final spec never reads an excluded column
    reads: list[str] = []
    try:
        spec = final_spec(state)
    except ValueError as exc:
        spec, bad_spec = None, f"The recorded FeatureSpec is invalid: {exc}"
    else:
        bad_spec = None
    if spec is None:
        checks.append(
            Check(
                id="excluded_not_in_spec",
                title="No excluded column appears in the final FeatureSpec",
                passed=False,
                critical=True,
                detail=bad_spec or "No final FeatureSpec is recorded in the run state.",
            )
        )
    else:
        try:
            reads = spec_input_columns(spec, list(state.dataset.columns), target)
            hit = sorted(set(reads) & set(excluded))
            checks.append(
                Check(
                    id="excluded_not_in_spec",
                    title="No excluded column appears in the final FeatureSpec",
                    passed=not hit,
                    critical=True,
                    detail=(
                        f"The final spec reads {len(reads)} column(s); none of the {len(excluded)} excluded "
                        f"column(s) ({', '.join(excluded) or 'none'}) is among them."
                        if not hit
                        else f"The final spec reads excluded column(s): {', '.join(hit)}."
                    ),
                )
            )
            checks.append(
                Check(
                    id="target_not_a_feature",
                    title="The target is not a model input",
                    passed=target not in reads,
                    critical=True,
                    detail=f"Target {target!r} is "
                    + ("used as a feature." if target in reads else "not read."),
                )
            )
        except FeatureSpecError as exc:
            checks.append(
                Check(
                    id="excluded_not_in_spec",
                    title="No excluded column appears in the final FeatureSpec",
                    passed=False,
                    critical=True,
                    detail=f"The final spec does not fit the dataset: {exc}",
                )
            )

    # 2. every experiment used the final spec (nothing trained on a different feature set)
    others = sorted({e.feature_spec_id for e in state.experiments} - ({spec.spec_id} if spec else set()))
    if state.experiments:
        checks.append(
            Check(
                id="experiments_use_final_spec",
                title="Every experiment used the final FeatureSpec",
                passed=not others,
                critical=True,
                detail=(
                    f"All {len(state.experiments)} experiment(s) used spec {spec.spec_id if spec else '?'}."
                    if not others
                    else f"Experiments used other feature spec(s): {', '.join(others)}."
                ),
            )
        )

    # 3. critical leakage findings are excluded (and the exclusion is approved), or kept by a HUMAN reviewer's
    # approved override_keep (a deliberate, typed, red-flagged choice; reported below by the advisory check
    # mandatory_exclusions_overridden). An override by the Principal (an LLM) still fails this check and blocks
    # the final evaluation: an LLM alone can never push a critical leak through.
    kept_on_purpose = {
        d.column for d in state.decisions
        if d.agent == "user" and d.action == "override_keep" and d.status == "approved" and d.column
    }  # fmt: skip
    unresolved = []
    for f in state.findings:
        if f.category == "leakage" and f.severity == "critical":
            unresolved += [c for c in f.columns if c not in excluded and c not in kept_on_purpose]
    unresolved = sorted(set(unresolved))
    n_crit = sum(1 for f in state.findings if f.category == "leakage" and f.severity == "critical")
    checks.append(
        Check(
            id="critical_leakage_excluded",
            title="Columns named in critical leakage findings are excluded",
            passed=not unresolved,
            critical=True,
            detail=(
                f"{n_crit} critical leakage finding(s); all their columns are excluded by approved decisions"
                + (
                    f" or kept by a human reviewer's override ({', '.join(sorted(kept_on_purpose))})."
                    if kept_on_purpose
                    else "."
                )
                if not unresolved
                else "Critical leakage column(s) not excluded by an approved decision: "
                + ", ".join(unresolved)
            ),
        )
    )

    # 3b. the mandatory exclusions, recomputed from TOOL outputs (never from LLM-written severities)
    mandatory = mandatory_exclusions(state, ctx.paths)
    overridden = set(state.overridden_columns())
    kept = sorted(p.column for p in mandatory if p.column not in excluded and p.column not in overridden)
    in_spec = sorted(p.column for p in mandatory if p.column in reads and p.column not in overridden)
    bad = sorted(set(kept) | set(in_spec))
    checks.append(
        Check(
            id="mandatory_exclusions_enforced",
            title="Every column the leakage tools flagged as critical is excluded",
            passed=not bad,
            critical=True,
            detail=(
                f"{len(mandatory)} column(s) are flagged critical by the leakage tools "
                f"({', '.join(p.column for p in mandatory) or 'none'}); each is excluded or was kept by an "
                "explicit override."
                if not bad
                else "Column(s) flagged critical by "
                + ", ".join(sorted({p.tool for p in mandatory if p.column in bad}))
                + " are still available to the model: "
                + ", ".join(bad)
            ),
        )
    )
    over_mand = sorted(p.column for p in mandatory if p.column in overridden)
    if over_mand:
        who = sorted(
            {"a human reviewer" if d.agent == "user" else "the Principal" for d in state.decisions
             if d.action == "override_keep" and d.column in over_mand}
        )  # fmt: skip
        checks.append(
            Check(
                id="mandatory_exclusions_overridden",
                title="No mandatory leakage exclusion was overridden",
                passed=False,
                critical=False,
                detail=f"{' and '.join(who).capitalize()} kept column(s) flagged critical by the leakage tools "
                "with an explicit override_keep: " + ", ".join(over_mand) + ". Treat the model with caution.",
            )
        )

    # 4. the held-out test split
    split = state.dataset.split
    finals = [r for r in state.tool_calls if r.tool == "final_holdout_evaluation" and r.ok]
    problems: list[str] = []
    if split is None:
        problems.append("no split exists")
    else:
        try:
            if _sha256_file(ctx.paths.test_parquet) != split.test_sha256:
                problems.append("test.parquet no longer matches its recorded hash")
        except FileNotFoundError:
            problems.append("test.parquet is missing")
        if inp.stage == "before_final":
            if split.final_eval_done:
                problems.append("the final-evaluation flag is already set")
            if finals:
                problems.append(f"{len(finals)} final_holdout_evaluation call(s) already recorded")
        else:
            if not split.final_eval_done:
                problems.append("the final evaluation never ran")
            if len(finals) != 1:
                problems.append(
                    f"{len(finals)} final_holdout_evaluation call(s) recorded, expected exactly one"
                )
    checks.append(
        Check(
            id="test_split_untouched" if inp.stage == "before_final" else "test_split_read_once",
            title=(
                "The held-out test split was not read before the final evaluation"
                if inp.stage == "before_final"
                else "The held-out test split was read exactly once, by the final evaluation"
            ),
            passed=not problems,
            critical=True,
            detail=(
                (
                    "No final_holdout_evaluation call, the flag is unset and the file hash matches."
                    if inp.stage == "before_final"
                    else "One final_holdout_evaluation call; the flag is set and the file hash matches."
                )
                if not problems
                else "; ".join(problems) + "."
            ),
        )
    )
    return LeakageChecklistOutput(
        **_finish("Leakage checklist", checks),
        excluded_columns=excluded,
        spec_reads=reads,
        mandatory_columns=[p.column for p in mandatory],
        overridden_columns=over_mand,
    )


# ======================================================================================================
# methodology_checklist
# ======================================================================================================
class MethodologyChecklistInput(ToolInput):
    agent_trial_cap: int | None = Field(
        None, ge=1, description="Maximum Optuna trials an agent run may spend. Default: limits.tuning."
    )


class MethodologyChecklistOutput(ChecklistOutput):
    metric: str | None
    selected_ref: str | None


def _primary(e: Experiment, metric: str) -> float | None:
    v = e.metrics.get(metric)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _se(e: Experiment, metric: str) -> float:
    std = e.metrics_std.get(metric)
    folds = int(e.cv.get("folds", 0) or 0)
    return float(std) / math.sqrt(folds) if std is not None and folds > 0 else 0.0


def baseline_spec_id(state: RunState) -> str:
    return with_exclusions(FeatureSpec(), state.excluded_columns()).spec_id


@tool()
def methodology_checklist(ctx: ToolContext, inp: MethodologyChecklistInput) -> MethodologyChecklistOutput:
    """Methodology checks over the recorded experiments and tool calls (see the module docstring)."""
    state, _ = _need_run(ctx, "methodology_checklist")
    assert ctx.paths is not None
    cap = inp.agent_trial_cap or state.limits.tuning.agent_max_trials
    checks: list[Check] = []
    exps = state.experiments
    sel = next((e for e in exps if e.id == state.best_experiment_id), None)
    metric = state.goal.metric or (exps[0].cv.get("metric") if exps else None)
    if sel is not None:
        metric = sel.cv.get("metric", metric)
    hib = bool(sel.cv.get("higher_is_better", True)) if sel is not None else True

    # 1. baseline beaten by more than one standard error
    dummy = next((e for e in exps if e.model_family == "dummy"), None)
    if sel is None or dummy is None or metric is None:
        checks.append(
            Check(
                id="baseline_beaten",
                title="The selected model beats the baseline by more than one standard error",
                passed=False,
                critical=True,
                detail="No selected model or no dummy baseline is recorded, so the comparison cannot be made.",
            )
        )
    else:
        m_sel, m_dum, se = _primary(sel, metric), _primary(dummy, metric), _se(sel, metric)
        gain = None if m_sel is None or m_dum is None else (m_sel - m_dum if hib else m_dum - m_sel)
        ok = gain is not None and gain > se
        checks.append(
            Check(
                id="baseline_beaten",
                title="The selected model beats the baseline by more than one standard error",
                passed=bool(ok),
                critical=True,
                detail=(
                    f"{sel.model_family} {metric} {m_sel:.4f} vs dummy {m_dum:.4f}: margin {gain:.4f} against "
                    f"one standard error of {se:.4f}."
                    if gain is not None
                    else "Scores are missing."
                ),
            )
        )
        lin = next((e for e in exps if e.model_family == "linear"), None)
        if lin is not None and sel.model_family != "linear":
            m_lin = _primary(lin, metric)
            g2 = None if m_lin is None or m_sel is None else (m_sel - m_lin if hib else m_lin - m_sel)
            checks.append(
                Check(
                    id="improves_on_linear",
                    title="The selected model improves on the linear baseline by more than one standard error",
                    passed=bool(g2 is not None and g2 > se),
                    critical=False,
                    detail=(
                        f"{sel.model_family} {metric} {m_sel:.4f} vs linear {m_lin:.4f}: margin {g2:.4f} "
                        f"against one standard error of {se:.4f}."
                        if g2 is not None
                        else "Scores are missing."
                    ),
                )
            )

    # 2. CV ran on train only, on the same folds for every model
    split = state.dataset.split
    n_train = split.n_train if split else None
    wrong_rows = [e.id for e in exps if e.cv.get("n_rows") != n_train]
    checks.append(
        Check(
            id="cv_on_train_only",
            title="Cross-validation ran on the train split only",
            passed=bool(exps) and not wrong_rows,
            critical=True,
            detail=(
                f"All {len(exps)} experiment(s) were cross-validated on {n_train} rows, the train split."
                if exps and not wrong_rows
                else (
                    "No experiments are recorded."
                    if not exps
                    else f"Experiment(s) {', '.join(wrong_rows)} used a different number of rows than the "
                    f"train split ({n_train})."
                )
            ),
        )
    )
    prints = {e.cv.get("fingerprint") for e in exps}
    checks.append(
        Check(
            id="same_folds",
            title="Every model was scored on identical folds",
            passed=len(prints) == 1,
            critical=True,
            detail=f"{len(prints)} distinct fold layout(s) across {len(exps)} experiment(s).",
        )
    )

    # 3. tuning budget
    trials, requested = 0, []
    for r in state.tool_calls[state.pass_start() :]:  # the budget applies per pass (see RunState.pass_start)
        if r.tool == "optuna_search" and r.ok:
            try:
                o = load_output(ctx.paths, r.output_id)
            except FileNotFoundError:
                continue
            out = o.get("output") or {}
            trials += int(out.get("n_complete", 0)) + int(out.get("n_pruned", 0))
            requested.append(int(out.get("n_trials_requested", 0)))
    over = trials > cap or any(n > cap for n in requested)
    checks.append(
        Check(
            id="tuning_budget_respected",
            title="The tuning budget was respected",
            passed=not over,
            critical=True,
            detail=(
                f"Optuna ran {trials} trial(s) in {len(requested)} search(es); the agent budget is {cap}."
                if requested
                else "No Optuna search was run."
            ),
        )
    )

    # 4. the overfit severity is reported for the selected model
    gaps = []
    for r in state.tool_calls:
        if r.tool == "overfit_gap" and r.ok:
            try:
                o = load_output(ctx.paths, r.output_id)
            except FileNotFoundError:
                continue
            if sel is not None and (o.get("input") or {}).get("cv_ref") == sel.ref:
                gaps.append((r.output_id, (o.get("output") or {}).get("severity")))
    checks.append(
        Check(
            id="overfit_reported",
            title="The overfit severity of the selected model is reported",
            passed=bool(gaps),
            critical=True,
            detail=(
                f"overfit_gap ran on the selected model ({gaps[-1][0]}): severity {gaps[-1][1]}."
                if gaps
                else "No overfit_gap result exists for the selected model."
            ),
        )
    )
    if gaps and gaps[-1][1] in ("high", "severe"):
        checks.append(
            Check(
                id="overfit_acceptable",
                title="The selected model does not overfit badly",
                passed=False,
                critical=False,
                detail=f"The train-vs-CV gap of the selected model is {gaps[-1][1]}.",
            )
        )

    # 5. the metric matches the task
    task = state.dataset.task_type
    problem = None
    try:
        if metric is None or task is None:
            problem = "metric or task type is unknown"
        else:
            get_metric(metric, task)
            if state.goal.metric and state.goal.metric != metric:
                problem = f"the goal metric is {state.goal.metric!r} but models were scored with {metric!r}"
            elif len({e.cv.get("metric") for e in exps}) > 1:
                problem = "experiments were scored with different metrics"
    except KeyError as exc:
        problem = str(exc.args[0])
    checks.append(
        Check(
            id="metric_matches_task",
            title="The metric is valid for the task and used everywhere",
            passed=problem is None,
            critical=True,
            detail=f"{metric} is a valid {task} metric used for every experiment."
            if problem is None
            else problem,
        )
    )

    # 6. the one-standard-error selection rule was followed
    if sel is not None and metric is not None:
        pool = [e for e in exps if e.model_family != "dummy"]
        scored = [(e, _primary(e, metric)) for e in pool]
        scored = [(e, v) for e, v in scored if v is not None]
        if scored:
            best, best_v = max(scored, key=lambda t: t[1] if hib else -t[1])
            se_b = _se(best, metric)
            sel_v = _primary(sel, metric)
            within = sel_v is not None and abs(sel_v - best_v) <= se_b + 1e-12
            simpler = [
                e.model_family
                for e, v in scored
                if abs(v - best_v) <= se_b + 1e-12
                and COMPLEXITY.get(e.model_family, 9) < COMPLEXITY.get(sel.model_family, 9)
            ]
            checks.append(
                Check(
                    id="selection_rule_followed",
                    title="The selected model is the simplest within one standard error of the best",
                    passed=bool(within and not simpler),
                    critical=True,
                    detail=(
                        f"Best {metric} is {best_v:.4f} ({best.model_family}), one standard error {se_b:.4f}; "
                        f"the selected {sel.model_family} scores {sel_v:.4f}"
                        + (
                            f", but simpler model(s) {', '.join(sorted(set(simpler)))} also qualify."
                            if simpler
                            else "."
                        )
                    ),
                )
            )

    # 7. a non-baseline FeatureSpec must have beaten the baseline spec by more than one standard error
    spec_json = state.feature_spec
    if spec_json is not None:
        spec = FeatureSpec.model_validate(spec_json)
        base_id = baseline_spec_id(state)
        if spec.spec_id == base_id:
            checks.append(
                Check(
                    id="feature_spec_justified",
                    title="The FeatureSpec beat the plain baseline spec by more than one standard error",
                    passed=True,
                    critical=True,
                    detail="The final spec is the plain baseline spec (no engineered features kept).",
                )
            )
        else:
            win = None
            for r in state.tool_calls:
                if r.tool != "evaluate_feature_set_cv" or not r.ok:
                    continue
                try:
                    out = (load_output(ctx.paths, r.output_id).get("output")) or {}
                except FileNotFoundError:
                    continue
                if (
                    (out.get("scored") or {}).get("spec_id") == spec.spec_id
                    and (out.get("compared") or {}).get("spec_id") == base_id
                    and out.get("beats_compared") is True
                ):
                    win = (r.output_id, out.get("gain"), out.get("se"))
            checks.append(
                Check(
                    id="feature_spec_justified",
                    title="The FeatureSpec beat the plain baseline spec by more than one standard error",
                    passed=win is not None,
                    critical=True,
                    detail=(
                        f"{win[0]}: gain {win[1]:.4f} over the baseline spec, one standard error {win[2]:.4f}."
                        if win
                        else f"No evaluate_feature_set_cv result shows spec {spec.spec_id} beating the baseline "
                        f"spec {base_id} by more than one standard error."
                    ),
                )
            )

    # 8. user-stated targets (critical): every recall / precision / F1 target parsed from the goal is either met
    #    according to threshold_analysis on the selected model, or that unmet result is cited by a finding.
    targets = state.goal.targets()
    if targets:
        rows = goal_target_status(state, ctx.paths)
        bad = [r for r in rows if r.status == "not_checked" or (r.status == "unmet" and not r.reported_in)]
        binary = task == "binary"
        checks.append(
            Check(
                id="goal_targets_met",
                title="User-stated targets are met or explicitly reported as unmet",
                passed=not bad and all(r.status != "not_applicable" for r in rows),
                critical=binary,
                detail="; ".join(  # no final period: agents quote this detail inside their own sentence
                    r.text
                    + (
                        f" ({r.output_id}; reported in {', '.join(r.reported_in)})"
                        if r.status == "unmet" and r.reported_in
                        else f" ({r.output_id}; NOT reported in any finding)"
                        if r.status == "unmet"
                        else f" ({r.output_id})"
                        if r.output_id
                        else ""
                    )
                    for r in rows
                ),
            )
        )

    # 9. calibration (advisory): the Brier score and calibration error of the selected classifier, as computed
    #    by calibration_check out-of-fold. Reported by the Critic; a poorly calibrated model is a caution, not a block.
    if sel is not None and task in ("binary", "multiclass"):
        cal = None
        for r in state.tool_calls:
            if r.tool != "calibration_check" or not r.ok:
                continue
            try:
                o = load_output(ctx.paths, r.output_id)
            except FileNotFoundError:
                continue
            if (o.get("input") or {}).get("cv_ref") == sel.ref:
                cal = (r.output_id, o.get("output") or {})
        if cal is not None and cal[1].get("brier") is not None:
            out = cal[1]
            checks.append(
                Check(
                    id="calibration_reasonable",
                    title="The predicted probabilities are reasonably calibrated",
                    passed=out.get("verdict") != "poorly_calibrated",
                    critical=False,
                    detail=(
                        f"{cal[0]}: Brier score {out['brier']:.4f} (always predicting the class shares scores "
                        f"{out['brier_reference']:.4f}); expected calibration error {out['ece']:.4f}, "
                        f"{str(out['verdict']).replace('_', ' ')}."
                    ),
                )
            )
    return MethodologyChecklistOutput(
        **_finish("Methodology checklist", checks),
        metric=metric,
        selected_ref=sel.ref if sel else None,
    )


# ======================================================================================================
# goal targets: status of each user-stated target, read from threshold_analysis outputs
# ======================================================================================================
class GoalTargetStatus(Row):
    metric: str  # recall | precision | f1
    min_value: float
    label: str  # "Recall ≥ 70%"
    status: Literal["met", "unmet", "not_checked", "not_applicable"]
    output_id: str | None = None  # the threshold_analysis output it was read from
    threshold: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    reported_in: list[str] = []  # ids of findings that cite that output
    text: str  # one line, e.g. "Recall ≥ 70%: met at threshold 0.32 (precision 49%)"


def _goal_line(label: str, metric: str, met: bool, p: dict) -> str:
    t, prec, rec, f1 = p.get("threshold"), p.get("precision"), p.get("recall"), p.get("f1")
    pc = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    at = f"threshold {t:.2f}" if t is not None else "the suggested threshold"
    if met:
        other = (
            f"precision {pc(prec)}" if metric == "recall"
            else f"recall {pc(rec)}" if metric == "precision"
            else f"precision {pc(prec)}, recall {pc(rec)}"
        )  # fmt: skip
        return f"{label}: met at {at} ({other})"
    got = {"recall": f"recall {pc(rec)}", "precision": f"precision {pc(prec)}"}.get(
        metric, "F1 n/a" if f1 is None else f"F1 {f1:.2f}"
    )
    return f"{label}: not met; the closest is {got} at {at}"


def goal_target_status(state: RunState, paths: RunPaths, ref: str | None = None) -> list[GoalTargetStatus]:
    """Status of every target in ``state.goal`` from the ``threshold_analysis`` outputs of the selected model
    (``ref``, default: the selected experiment's; before one is selected, the latest analysis). Copies and
    compares tool numbers only; computes nothing."""
    targets = state.goal.targets()
    if not targets:
        return []
    if ref is None:
        sel = next((e for e in state.experiments if e.id == state.best_experiment_id), None)
        ref = sel.ref if sel else None
    outs: list[tuple[str, dict]] = []
    for r in state.tool_calls:
        if r.tool != "threshold_analysis" or not r.ok:
            continue
        try:
            doc = load_output(paths, r.output_id)
        except FileNotFoundError:
            continue
        if ref is None or (doc.get("input") or {}).get("cv_ref") == ref:
            outs.append((r.output_id, doc.get("output") or {}))
    rows: list[GoalTargetStatus] = []
    for t in targets:
        label = t.label()
        if state.dataset.task_type not in (None, "binary"):
            rows.append(
                GoalTargetStatus(
                    metric=t.metric, min_value=t.min_value, label=label, status="not_applicable",
                    text=f"{label}: not checkable here; threshold analysis needs a yes/no (binary) target",
                )
            )  # fmt: skip
            continue
        hit = None
        for oid, o in outs:  # the latest analysis of this exact target wins
            if o.get("target_kind") == t.metric and o.get("target_value") is not None:
                if abs(float(o["target_value"]) - t.min_value) < 1e-9:
                    hit = (oid, o)
        if hit is None:
            rows.append(
                GoalTargetStatus(
                    metric=t.metric, min_value=t.min_value, label=label, status="not_checked",
                    text=f"{label}: not checked on the selected model yet",
                )
            )  # fmt: skip
            continue
        oid, o = hit
        p = o.get("recommended") or {}
        met = bool(o.get("target_met"))
        rows.append(
            GoalTargetStatus(
                metric=t.metric,
                min_value=t.min_value,
                label=label,
                status="met" if met else "unmet",
                output_id=oid,
                threshold=p.get("threshold"),
                precision=p.get("precision"),
                recall=p.get("recall"),
                f1=p.get("f1"),
                reported_in=[f.id for f in state.findings if any(ev.output_id == oid for ev in f.evidence)],
                text=_goal_line(label, t.metric, met, p),
            )
        )
    return rows


# ======================================================================================================
# cluster_checklist
# ======================================================================================================
class ClusterChecklistInput(ToolInput):
    pass


@tool()
def cluster_checklist(ctx: ToolContext, inp: ClusterChecklistInput) -> ChecklistOutput:
    """Checks for a clustering run: scaling applied, identifiers / constants / excluded columns left out, k
    chosen by the rule, clusters stable and better than structure-free data, no single giant cluster."""
    state, _ = _need_run(ctx, "cluster_checklist")
    assert ctx.paths is not None
    res = state.clustering
    if res is None:
        raise RuntimeError("cluster_checklist needs a finished clustering step.")
    prep = load_output(ctx.paths, res.preprocess_output_id)["output"]
    scores = load_output(ctx.paths, res.choose_k_output_id)["output"]
    rec = load_output(ctx.paths, res.recommend_output_id)["output"]
    used = prep["input_columns"]
    checks = [
        Check(
            id="scaling_applied",
            title="Numbers were standardized and categories encoded before measuring distance",
            passed=bool(prep["scaled"]),
            critical=True,
            detail=prep["summary"],
        )
    ]
    meta = {c.name: c for c in state.dataset.columns}
    banned = set(state.excluded_columns()) | {
        c.name for c in state.dataset.columns if c.semantic_type == "id_like" or c.n_unique < 2
    }
    banned -= set(state.overridden_columns())
    bad = sorted(set(used) & banned)
    checks.append(
        Check(
            id="ids_and_constants_excluded",
            title="Identifiers, constants and excluded columns are not used",
            passed=not bad and all(c in meta for c in used),
            critical=True,
            detail=f"The clustering reads {len(used)} column(s); none is an identifier, a constant or excluded."
            if not bad
            else f"The clustering reads column(s) it must not: {', '.join(bad)}.",
        )
    )
    algo, chosen, _ = pick_clustering(
        scores["rows"],
        tolerance=rec["tolerance"],
        stability_threshold=rec["stability_threshold"],
        min_excess=rec["min_excess"],
        min_silhouette=rec["min_silhouette"],
    )
    want = None if chosen is None else int(chosen["k"])
    followed = res.k == want and res.k == rec["k"] and (res.k is None or res.algorithm == algo)
    followed = (
        followed and rec["stability_threshold"] >= STABILITY_THRESHOLD and rec["min_excess"] >= MIN_EXCESS
    )
    checks.append(
        Check(
            id="k_chosen_by_rule",
            title="The number of clusters follows the recommendation rule",
            passed=followed,
            critical=True,
            detail=(
                "The rule finds no meaningful clusters, and none are reported."
                if want is None
                else f"The rule picks k = {want} ({algo}) and the run uses it."
            )
            if followed
            else f"The run uses k = {res.k} but the rule (with the standard thresholds) picks {want}.",
        )
    )
    if res.meaningful:
        checks.append(
            Check(
                id="stability_above_threshold",
                title="The clusters are stable when the data is resampled",
                passed=rec["stability"] >= STABILITY_THRESHOLD,
                critical=True,
                detail=f"Stability (mean adjusted Rand index) {rec['stability']:.2f}; required {STABILITY_THRESHOLD:.2f}.",
            )
        )
        checks.append(
            Check(
                id="better_than_no_structure",
                title="The clusters are better separated than structure-free data",
                passed=rec["excess"] >= MIN_EXCESS,
                critical=True,
                detail=f"Silhouette {rec['silhouette']:.2f} against {rec['null_silhouette']:.2f} for "
                f"structure-free data; required margin {MIN_EXCESS:.2f}.",
            )
        )
        fit = load_output(ctx.paths, res.profile_output_id)["output"]
        shares = [c["share"] for c in fit["clusters"]]
        checks.append(
            Check(
                id="no_giant_cluster",
                title="No single cluster holds most of the rows",
                passed=max(shares) <= GIANT_CLUSTER_SHARE,
                critical=False,
                detail=f"The largest cluster holds {max(shares):.0%} of the rows, the smallest {min(shares):.0%}.",
            )
        )
        silhouette_ok = rec["silhouette"] >= 0.35
        checks.append(
            Check(
                id="clearly_separated",
                title="The clusters are clearly separated (not just overlapping regions)",
                passed=silhouette_ok,
                critical=False,
                detail=f"Silhouette {rec['silhouette']:.2f}."
                + ("" if silhouette_ok else " The segments overlap: many rows sit between them."),
            )
        )
    return ChecklistOutput(**_finish("Clustering checklist", checks))
