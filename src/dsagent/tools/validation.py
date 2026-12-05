"""Model validation document: what a reviewer needs to audit a run, in one place.

``render_validation_doc`` writes ``runs/<run_id>/model_validation.md`` and ``.html``. It is built only from
saved tool outputs and recorded decisions (no LLM, no new statistics): purpose, data and its hashes, data
quality, excluded columns with evidence, playbooks applied, methodology, performance, explanation, the
Critic's checklists, human approvals, what went wrong, limitations and how to reproduce the run. LLM prose it
quotes (findings, rationales) must resolve its placeholders, exactly as in the report. A run that stopped
early gets a document that says so.
"""

from __future__ import annotations

import platform
from importlib import metadata
from typing import Any

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, tool
from dsagent.core.paths import RunPaths
from dsagent.core.state import Artifact, RunState, utcnow
from dsagent.tools.export import EXPORT_DIR
from dsagent.tools.reporting import (
    RenderReportInput,
    _Builder,
    fmt,
    render_html,
    render_markdown,
)

VALIDATION_FILES = ("model_validation.md", "model_validation.html")
_ISSUE_TOOLS = (
    "target_distribution", "duplicates", "constant_and_near_constant", "id_like_columns", "high_cardinality",
    "outliers", "type_inconsistencies", "single_feature_leakage_screen", "temporal_leakage_check",
    "target_proxy_names",
)  # fmt: skip
_PACKAGES = ("dsagent", "scikit-learn", "lightgbm", "xgboost", "optuna", "shap", "numpy", "polars")
_SERIOUS = ("medium", "high", "critical")


class ValidationDocInput(ToolInput):
    pass


class ValidationDocOutput(ToolOutput):
    md_path: str  # relative to runs/<run_id>/
    html_path: str
    n_sections: int
    run_completed: bool  # the final evaluation (or, for clustering, the report) was reached


def _evidence(state: RunState, refs: list) -> str:
    tools = {r.output_id: r.tool for r in state.tool_calls}
    return ", ".join(f"{e.output_id}.{e.field}" for e in refs if e.output_id in tools) or "none recorded"


def _versions() -> list[list[str]]:
    rows = [["python", platform.python_version()]]
    for name in _PACKAGES:
        try:
            rows.append([name, metadata.version(name)])
        except metadata.PackageNotFoundError:
            continue
    return rows


class _Document(_Builder):
    def __init__(self, state: RunState, paths: RunPaths) -> None:
        super().__init__(state, paths, RenderReportInput(executive_summary=""))

    @property
    def completed(self) -> bool:
        if self.s.is_clustering:
            return self.data.last("render_report") is not None
        return self.data.last("final_holdout_evaluation") is not None

    def build(self) -> None:
        self.purpose()
        self.data_source()
        self.quality()
        self.exclusions()
        self.playbooks()
        self.methodology()
        self.performance()
        self.explainability()
        if self.s.is_clustering:
            self.cluster_critic_section()
        else:
            self.critic_section()
        self.approvals()
        self.recovery_section()
        self.limitations()
        self.reproducibility()

    def purpose(self) -> None:
        s, d = self.s, self.s.dataset
        self.add("h1", "Model validation document")
        if not self.completed:
            self.add(
                "alert",
                f"This run did not reach its final result ({s.stop_reason or 'still in progress'}). "
                "The document covers only what was done.",
            )
        self.h2("1. Purpose and goal")
        rows = [
            ["Goal, as stated by the user", s.goal.text],
            ["Task", d.task_type or "not determined"],
            ["Target column", d.target or "none"],
            ["Primary metric", "silhouette and stability" if s.is_clustering else s.goal.metric or "default"],
            ["Targets parsed from the goal", "; ".join(t.label() for t in s.goal.targets()) or "none"],
            [
                "Who did the analysis",
                "Autopilot: a fixed recipe, no AI model"
                if s.mode == "autopilot"
                else "AI agents; every number comes from a deterministic tool",
            ],
            ["How the run ended", s.stop_reason or "in progress"],
        ]
        models = (s.llm_usage or {}).get("by_model") or {}
        if models:
            rows.append(["Language models used", ", ".join(sorted(models))])
        self.add("table", ["", ""], rows)

    def data_source(self) -> None:
        d = self.s.dataset
        self.h2("2. Data source")
        rows = [
            ["File", d.filename],
            ["SHA-256 of the uploaded file", d.sha256],
            ["Rows (original / used)", f"{d.n_rows_original} / {d.n_rows_used}"],
            ["Columns", d.n_cols],
            ["Sampled", "yes" if d.sampled else "no"],
            ["Time column", d.time_column or "none"],
        ]
        if d.split:
            rows += [["SHA-256 of the training split", d.split.train_sha256],
                     ["SHA-256 of the held-out split", d.split.test_sha256]]  # fmt: skip
        elif d.unsplit_sha256:
            rows.append(["SHA-256 of the data used (no split)", d.unsplit_sha256])
        self.add("table", ["", ""], rows)
        if d.coercions:
            self.add("h3", "Repairs made when the file was read")
            self.add(
                "table",
                ["Column", "Read as", "Values converted", "Values not readable"],
                [[c.column, c.kind, c.n_converted, c.n_unparsed] for c in d.coercions],
            )
        if d.na_tokens_replaced:
            self.add(
                "p",
                "Blank or placeholder cells read as missing: "
                + ", ".join(f"{k} ({v})" for k, v in d.na_tokens_replaced.items())
                + ".",
            )

    def quality(self) -> None:
        self.h2("3. Data quality issues")
        rows: list[list[Any]] = []
        for name in _ISSUE_TOOLS:
            out = self.data.last(name)
            if out is None:
                continue
            for i, issue in enumerate(out.output.get("issues") or []):
                if issue.get("severity") in _SERIOUS:
                    rows.append(
                        [
                            issue["severity"],
                            issue["kind"],
                            ", ".join(issue.get("columns") or []),
                            issue["message"],
                            f"{out.id}.issues[{i}]",
                        ]  # fmt: skip
                    )
        if rows:
            self.add("p", "Issues of medium severity or above, as reported by the data tools:")
            self.add("table", ["Severity", "Issue", "Columns", "Detail", "Evidence"], rows)
        else:
            self.add("p", "No data tool reported an issue of medium severity or above.")
        self.add("h3", "Data Auditor's findings")
        self.findings("data_auditor")

    def exclusions(self) -> None:
        s = self.s
        self.h2("4. Excluded columns")
        excluded = s.excluded_columns()
        if not excluded:
            self.add("p", "No column was excluded from modeling.")
        rows = []
        for d in s.decisions:
            if d.action != "exclude_column" or d.status != "approved" or d.column not in excluded:
                continue
            why = d.rationale if d.agent == "user" else self.prose(d.rationale, f"{d.id} rationale")
            by = {"user": "reviewer", "policy": "policy (code, from tool evidence)"}.get(d.agent, d.agent)
            rows.append([d.column, by, why, _evidence(s, d.evidence)])
        if rows:
            self.add("table", ["Column", "Excluded by", "Reason", "Evidence"], rows)

    def playbooks(self) -> None:
        self.h2("5. Playbooks applied")
        if not self.s.playbooks:
            self.add("p", "No situational playbook matched this run.")
            return
        grouped: dict[str, dict[str, Any]] = {}
        for p in self.s.playbooks:
            g = grouped.setdefault(p.name, {"agents": [], "reasons": [], "evidence": [], "notes": []})
            for key, values in (
                ("agents", [p.agent + (" (read)" if p.via == "agent_read" else "")]),
                ("reasons", p.reasons if p.via == "trigger" else []),
                ("evidence", [f"{e.output_id}.{e.field}" for e in p.evidence]),
                ("notes", [p.note] if p.note else []),
            ):
                g[key] += [v for v in values if v not in g[key]]
        self.add(
            "table",
            ["Playbook", "Given to", "Why it applied", "Evidence", "Notes"],
            [
                [
                    name,
                    ", ".join(g["agents"]),
                    "; ".join(g["reasons"]),
                    ", ".join(g["evidence"]) or "goal text",
                    "; ".join(g["notes"]),
                ]  # fmt: skip
                for name, g in grouped.items()
            ],
        )

    def methodology(self) -> None:
        s, d = self.s, self.s.dataset
        self.h2("6. Methodology")
        if s.is_clustering:
            self.add("p", "Clustering has no target, so there is no held-out test set; every row was used.")
            self.choose_k_table()
            return
        exp = next((e for e in s.experiments if e.selected), None)
        lb = self.data.last("leaderboard")
        spent = [o.output for o in self.data.all("optuna_search", current_pass=True)]
        trials = sum(int(o.get("n_complete", 0)) + int(o.get("n_pruned", 0)) for o in spent)
        rows = [
            [
                "Held-out split",
                f"{d.split.strategy}, {d.split.n_train} train / {d.split.n_test} test, made once at "
                "upload and read only by the final evaluation"
                if d.split
                else "not made",
            ],
            [
                "Cross-validation",
                f"{exp.cv.get('scheme')}, {exp.cv.get('folds')} folds, seed {exp.cv.get('seed')}, "
                "identical folds for every model; preprocessing refit inside each fold"
                if exp
                else "not run",
            ],
            ["Feature set", (self._spec_id() + ". " + self._spec_text()) if s.feature_spec else "not chosen"],
            ["Models compared", ", ".join(dict.fromkeys(e.model_family for e in s.experiments)) or "none"],
            [
                "Tuning budget",
                f"{s.limits.tuning.agent_max_trials} search trials allowed; {trials} used"
                if spent
                else f"{s.limits.tuning.agent_max_trials} search trials allowed; no search was completed",
            ],
            [
                "Selection rule",
                "best cross-validated score, replaced by a simpler model within one standard error of it",
            ],
        ]
        if lb is not None:
            rows.append(["Selection made", f"{lb.output['selection_reason']} ({lb.id})"])
        self.add("table", ["", ""], rows)

    def choose_k_table(self) -> None:
        scores, rec = self.data.last("choose_k"), self.data.last("recommend_k")
        if scores is None or rec is None:
            self.add("note", "The clustering step did not run.")
            return
        prep = self.data.last("cluster_preprocess")
        if prep is not None:
            self.add("p", f"Preparation ({prep.id}): {prep.output['summary']}")
        self.add("p", f"Choice of k ({rec.id}): {rec.output['reason']}")
        self.add(
            "table",
            ["k", "Silhouette", "Structure-free silhouette", "Stability (resampled)"],
            [
                [r["k"], fmt(r["silhouette"], 3), fmt(r["null_silhouette"], 3), fmt(r["stability"], 2)]
                for r in scores.output["rows"]
            ],
        )

    def performance(self) -> None:
        self.h2("7. Performance")
        if self.s.is_clustering:
            rec = self.data.last("recommend_k")
            if rec is None:
                self.add("note", "No clustering result.")
                return
            o = rec.output
            rows = [["Verdict", o["verdict"]]]
            if o["meaningful"]:
                rows += [["Segments", o["k"]], ["Method", o["algorithm_name"]],
                         ["Silhouette", fmt(o["silhouette"], 3)],
                         ["Silhouette on structure-free data", fmt(o["null_silhouette"], 3)],
                         ["Stability (1 = identical when resampled)", fmt(o["stability"], 3)]]  # fmt: skip
            self.add("table", ["Result", "Value"], rows)
            return
        fe = self.data.last("final_holdout_evaluation")
        if fe is None:
            self.add("alert", "The final evaluation did not run: there is no held-out result for this model.")
        else:
            o = fe.output
            self.add("h3", "Cross-validation (train) against the held-out test")
            self.add(
                "table",
                ["Metric", "CV mean", "CV std", "Held-out test"],
                [[m["metric"], fmt(m["cv_mean"]), fmt(m["cv_std"]), fmt(m["test"])] for m in o["metrics"]],
            )
            self.add("p", f"{o['summary']} ({fe.id})")
        base = self.data.last("baseline")
        if base is not None:
            self.add("h3", "Baseline")
            self.add("p", f"{base.output['summary']} ({base.id})")
        self.add("h3", "Calibration")
        cal = self.data.last("calibration_check", current_pass=True)
        if cal is not None:
            self.add("p", f"{cal.output['summary']} ({cal.id})")
        else:
            self.add(
                "p",
                "No calibration check was run"
                + (" (regression)." if self.s.dataset.task_type == "regression" else "."),
            )
        if self.s.dataset.task_type == "binary":
            self.add("h3", "Decision threshold against the goal")
            found = self.data.all("threshold_analysis", current_pass=True)
            if not self.s.goal.targets():
                self.add("p", "The goal states no recall, precision or F1 target.")
                found = found[-1:]
            else:
                found = found[-len(self.s.goal.targets()) :]
            if not found:
                self.add("p", "No threshold analysis was run.")
            for t in found:
                self.add("p", f"{t.output['summary']} ({t.id})")

    def explainability(self) -> None:
        self.h2("8. Explainability")
        if self.s.is_clustering:
            prof = self.data.last("cluster_profiles")
            if prof is None or not self.s.segments:
                self.add("p", "No segments were described.")
            else:
                sizes = {c["cluster"]: c for c in prof.output["clusters"]}
                self.add(
                    "table",
                    ["Segment", "Name", "Rows", "Share"],
                    [
                        [g.cluster, g.name, sizes[g.cluster]["size"], f"{sizes[g.cluster]['share']:.1%}"]
                        for g in self.s.segments
                        if g.cluster in sizes
                    ],
                )
            self.findings("explainer")
            return
        sg = self.data.last("shap_global")
        if sg is not None:
            self.add("p", f"{sg.output['summary']} ({sg.id})")
            self.add(
                "table",
                ["Feature", "Mean |SHAP|", "Share"],
                [
                    [f["feature"], fmt(f["mean_abs_shap"]), f"{f['share']:.1%}"]
                    for f in sg.output["features"][:10]
                ],
            )
        elif not self.permutation_section():
            self.add("alert", "No explanation of the model was produced.")
        self.findings("explainer")

    def approvals(self) -> None:
        s = self.s
        self.h2("10. Human approvals and overrides")
        hr = s.human_review
        if hr is None:
            self.add(
                "p",
                "No human review was requested for this run: the proposed decisions took effect "
                "automatically."
                if s.auto_approve
                else "No human review has happened; decisions are still waiting for approval.",
            )
        elif hr.status == "pending":
            self.add("alert", "A human review is still pending.")
        else:
            self.add(
                "p",
                f"A reviewer answered on {hr.resolved_at:%Y-%m-%d %H:%M} UTC about {len(hr.decision_ids)} "
                "proposed decision(s).",
            )
            if hr.actions:
                self.add(
                    "table",
                    ["Decision", "Answer", "Reason given"],
                    [[a.decision_id, a.action, a.reason or "-"] for a in hr.actions],
                )
        for col in s.overridden_columns():
            keep = next(d for d in reversed(s.decisions) if d.action == "override_keep" and d.column == col)
            who = "reviewer" if keep.agent == "user" else keep.agent
            why = (
                keep.rationale if keep.agent == "user" else self.prose(keep.rationale, f"{keep.id} rationale")
            )
            self.add(
                "alert",
                f"OVERRIDE: '{col}' was excluded by policy from tool evidence but kept by the {who}. "
                f'Reason: "{why}"',
            )

    def limitations(self) -> None:
        s, d = self.s, self.s.dataset
        self.h2("12. Limitations")
        items = [
            "No tool in this workbench measures fairness, causal effects or drift over time; a "
            "model's drivers are not causes.",
        ]
        if s.is_clustering:
            items.append("Segments have no ground truth: stability and separation are the only checks.")
        elif d.split:
            items.append(
                "Performance was measured on one held-out split of one file; data from another "
                "period or source may behave differently."
            )
            if d.split.strategy != "time" and any(c.semantic_type == "datetime" for c in d.columns):
                items.append(
                    "The data has dates but the split was not time-based: future performance is untested."
                )
        if d.sampled:
            items.append(f"Only a sample of {d.n_rows_used} of {d.n_rows_original} rows was used.")
        if s.mode == "autopilot":
            items.append("No AI model judged what the columns mean (Autopilot).")
        if not s.critic_signoff:
            items.append("The Critic did not sign this run off.")
        for name in ("leakage_checklist", "methodology_checklist", "cluster_checklist"):
            out = self.data.last(name)
            if out is not None:
                items += [
                    f"Checklist item not passed: {c['title']}. {c['detail']} ({out.id})"
                    for c in out.output["checks"]
                    if not c["passed"]
                ]
        skipped = [r for r in s.recoveries if r.kind == "skip"]
        items += [f"Step '{r.step}': {r.action}." for r in skipped]
        if any(r.kind == "fallback" and r.ok for r in s.recoveries):
            items.append("Some steps were completed by a fallback; see the section on what went wrong.")
        self.add("ul", items)
        serious = [f for f in s.findings if f.severity in ("high", "critical") and f.agent != "data_auditor"]
        if serious:
            self.add("h3", "Serious findings raised during the analysis")
            for f in serious:
                self.finding(f)

    def reproducibility(self) -> None:
        s = self.s
        self.h2("13. Reproducibility")
        names = ("pipeline.py", "requirements.txt")
        code = [f"{EXPORT_DIR}/{n}" for n in names if (self.paths.dir / EXPORT_DIR / n).exists()]
        card = self.data.last("save_final_model")
        rows = [
            ["Run id", s.run_id],
            ["Random seed", s.limits.seed],
            ["Code that rebuilds the model", ", ".join(code) or "not generated"],
            ["Saved model", card.output["summary"] if card else "not saved"],
            ["Tool calls recorded", f"{len(s.tool_calls)} (inputs and outputs under outputs/)"],
            ["Generated", utcnow().strftime("%Y-%m-%d %H:%M UTC")],
        ]
        self.add("table", ["", ""], rows)
        self.add("table", ["Software", "Version"], _versions())

    # numbered headings for the sections inherited from the report
    def h2(self, text: str) -> None:
        renamed = {
            "Critic review (before final evaluation)": "9. Critic checklist",
            "Critic review": "9. Critic checklist",
            "What went wrong and how it was handled": "11. What went wrong and how it was handled",
        }
        super().h2(renamed.get(text, text))


@tool()
def render_validation_doc(ctx: ToolContext, inp: ValidationDocInput) -> ValidationDocOutput:
    """Write ``model_validation.md`` and ``model_validation.html`` for this run from saved tool outputs and
    recorded decisions only. Safe to run again; it overwrites the two files."""
    if ctx.state is None or ctx.paths is None:
        raise RuntimeError("render_validation_doc needs a persisted run (ToolContext.from_run).")
    state, paths = ctx.state, ctx.paths
    doc = _Document(state, paths)
    doc.build()
    title = f"Model validation - {state.goal.text[:60]}"
    (paths.dir / "model_validation.md").write_text(render_markdown(doc.blocks), encoding="utf-8")
    (paths.dir / "model_validation.html").write_text(render_html(doc.blocks, title, None), encoding="utf-8")
    have = {a.path for a in state.artifacts}
    for fname, mime in (("model_validation.md", "text/markdown"), ("model_validation.html", "text/html")):
        if fname not in have:
            state.artifacts.append(
                Artifact(id=fname, kind="report", path=fname, mime=mime, produced_by="render_validation_doc")
            )
    return ValidationDocOutput(
        summary=f"Wrote model_validation.md and model_validation.html ({doc.n_sections} sections)"
        + ("." if doc.completed else "; the run did not reach its final result."),
        md_path="model_validation.md",
        html_path="model_validation.html",
        n_sections=doc.n_sections,
        run_completed=doc.completed,
    )
