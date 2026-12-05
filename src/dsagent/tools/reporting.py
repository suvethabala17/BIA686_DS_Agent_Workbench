"""Report: a template the Principal fills (there is no separate Reporter agent).

``render_report`` turns a finished run into ``runs/<run_id>/report.html`` and ``report.md``. Every number in the
report comes from a saved tool output:

- sections built from tool outputs (leaderboard, curves, SHAP, CV vs held-out test, checklists, run stats) are
  formatted here, deterministically;
- LLM prose (the executive summary, findings, decisions, the Critic's findings) carries ``{{ref:...}}``
  placeholders that are resolved from the outputs. Rendering FAILS (``ReportError``) when a placeholder cannot
  be resolved or when LLM prose contains a bare number. Column and feature names may appear as plain text.

The Plotly charts are the figure JSON the tools produced (validation curves, leaderboard, SHAP bars); they are
embedded in the HTML and also saved under ``artifacts/`` (``.json`` and a standalone ``.html``).
"""

from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, load_output, tool
from dsagent.core.paths import RunPaths
from dsagent.core.refs import RefError, RefResolver, find_bare_numbers
from dsagent.core.state import Artifact, Finding, RunState, utcnow
from dsagent.tools.charts import PALETTE
from dsagent.tools.critique import names_for_run

logger = logging.getLogger("dsagent.tools.reporting")


class ReportError(RuntimeError):
    """The report cannot be rendered: an unresolved reference, or a bare number in LLM prose."""


# warnings the "What went wrong" section already tells
RECOVERY_WARNINGS = ("STEP_FALLBACK", "STEP_SKIPPED", "STEP_STOPPED")
RECOVERY_LABELS = {
    "retry": "Retry",
    "fallback": "Fallback",
    "skip": "Skipped",
    "stop": "Run stopped",
    "profile_switch": "LLM profile switch",
}


def recovery_rows(state: RunState) -> list[list[Any]]:
    """One table row per thing the orchestrator had to handle (recorded by code, not by a model)."""
    return [
        [
            RECOVERY_LABELS[r.kind] + ("" if r.ok else " (failed)"),
            f"{r.step_id} ({r.step})" if r.step_id else r.step,
            r.agent,
            r.action,
            r.reason,
        ]
        for r in state.recoveries
    ]


# ---- inputs / outputs ---------------------------------------------------------------------------------
class RenderReportInput(ToolInput):
    executive_summary: str = Field(
        description="2-5 sentences for a business reader. Numbers only as {{ref:<output_id>.<path>}} placeholders."
    )
    limitations: str = Field("", description="Optional caveats. Numbers only as placeholders.")
    next_steps: list[str] = Field(default_factory=list, description="Optional suggestions, no bare numbers.")
    inline_plotly: bool = Field(True, description="Embed plotly.js so the HTML works offline.")


class RenderReportOutput(ToolOutput):
    html_path: str  # relative to runs/<run_id>/
    md_path: str
    n_refs_resolved: int
    n_charts: int
    n_sections: int


# ---- a tiny document model: blocks rendered to both HTML and Markdown ----------------------------------
Block = tuple  # ("h1"|"h2"|"h3", text) ("p", text) ("note", text) ("ul", [text]) ("table", headers, rows)
#                ("chart", name, figure, caption) ("finding", severity, title, detail, meta)


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _md_cell(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def fmt(v: Any, nd: int = 4) -> str:
    """Deterministic display of a tool value."""
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1e5 else f"{v:.{nd}f}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={fmt(x)}" for k, x in v.items())
    return str(v)


@dataclass
class Out:
    id: str
    tool: str
    agent: str | None
    input: dict[str, Any]
    output: dict[str, Any]


class _Data:
    """Read-only access to a run's saved tool outputs."""

    def __init__(self, state: RunState, paths: RunPaths) -> None:
        self.state, self.paths = state, paths
        self._cache: dict[str, Out] = {}

    def all(self, tool_name: str, agent: str | None = None, current_pass: bool = False) -> list[Out]:
        """Successful outputs of ``tool_name`` in call order. ``current_pass`` leaves out model-building work
        a Critic reopen superseded (see ``RunState.pass_start``)."""
        out = []
        start = self.state.pass_start() if current_pass else 0
        for r in self.state.tool_calls[start:]:
            if r.tool != tool_name or not r.ok or (agent is not None and r.agent != agent):
                continue
            if r.output_id not in self._cache:
                try:
                    d = load_output(self.paths, r.output_id)
                except FileNotFoundError:
                    continue
                self._cache[r.output_id] = Out(
                    r.output_id, r.tool, r.agent, d.get("input") or {}, d.get("output") or {}
                )
            out.append(self._cache[r.output_id])
        return out

    def last(
        self, tool_name: str, agent: str | None = None, where=None, current_pass: bool = False
    ) -> Out | None:
        hits = [o for o in self.all(tool_name, agent, current_pass) if where is None or where(o)]
        return hits[-1] if hits else None


# ---- the report builder -------------------------------------------------------------------------------
class _Builder:
    def __init__(self, state: RunState, paths: RunPaths, inp: RenderReportInput) -> None:
        self.s, self.paths, self.inp = state, paths, inp
        self.data = _Data(state, paths)
        self.resolver = RefResolver(paths, state)
        self.names = names_for_run(state, paths)
        for rec in state.tool_calls:  # category values a segment description may mention, even with digits
            if rec.ok and rec.tool == "cluster_profiles":
                prof = load_output(paths, rec.output_id)["output"]
                self.names += [str(r["value"]) for c in prof["clusters"] for r in c["categories"]]
        self.names += [seg.name for seg in state.segments]
        self.blocks: list[Block] = []
        self.charts: dict[str, dict] = {}  # artifact name -> figure
        self.chart_src: dict[str, tuple[str, str]] = {}  # artifact name -> (tool, output_id)
        self.n_refs = 0
        self.n_sections = 0

    # -- LLM prose: resolve placeholders, refuse bare numbers --
    def prose(self, text: str, where: str) -> str:
        from dsagent.core.refs import extract_refs

        try:
            out = self.resolver.resolve(text)
        except RefError as exc:
            raise ReportError(f"{where}: {exc}") from None
        bare = find_bare_numbers(text, self.names)
        if bare:
            raise ReportError(
                f"{where}: bare number(s) {bare[:4]} in LLM prose; use {{{{ref:...}}}} placeholders"
            )
        self.n_refs += len(extract_refs(text))
        return out

    # -- blocks --
    def h2(self, text: str) -> None:
        self.n_sections += 1
        self.blocks.append(("h2", text))

    def add(self, *block: Any) -> None:
        self.blocks.append(block)

    def chart(self, out: Out | None, fig_key: str, caption: str) -> None:
        if out is None or not out.output.get(fig_key):
            return
        name = out.id if fig_key == "figure" else f"{out.id}-{fig_key}"
        self.charts[name] = out.output[fig_key]
        self.chart_src[name] = (out.tool, out.id)
        self.add("chart", name, out.output[fig_key], caption)

    def findings(self, agent: str, heading: str | None = None, category: str | None = None) -> None:
        fs = [f for f in self.s.findings if f.agent == agent and (category is None or f.category == category)]
        if not fs:
            self.add("note", "No findings were recorded for this stage.")
            return
        if heading:
            self.add("h3", heading)
        for f in fs:
            self.finding(f)

    def finding(self, f: Finding) -> None:
        cols = f"columns: {', '.join(f.columns)}" if f.columns else ""
        ev = ", ".join(f"{e.output_id}.{e.field}" for e in f.evidence)
        self.add(
            "finding",
            f.severity,
            self.prose(f.title, f"{f.id} title"),
            self.prose(f.detail, f"{f.id} detail"),
            " | ".join(x for x in (f"{f.id}", cols, f"evidence: {ev}" if ev else "") if x),
        )

    # -- sections --
    def build(self) -> None:
        if self.s.is_clustering:
            self.header()
            self.cluster_summary()
            self.data_section()
            self.choose_k_section()
            self.segments_section()
            self.cluster_critic_section()
            self.recovery_section()
            self.stats_section()
            return
        self.header()
        self.executive_summary()
        self.data_section()
        self.features_section()
        self.models_section()
        self.tuning_section()
        self.shap_section()
        self.final_section()
        self.critic_section()
        self.recovery_section()
        self.stats_section()

    def header(self) -> None:
        s, d = self.s, self.s.dataset
        self.add("h1", "Data science report")
        if s.mode == "autopilot":
            self.add(
                "note",
                "Autopilot — no AI reasoning. A fixed recipe ran the analysis and every sentence is a template "
                "filled with tool results. Nothing judged what the columns mean.",
            )
        meta = [
            ("Run", s.run_id),
            ("Dataset", f"{d.filename} ({d.n_rows_used} rows, {d.n_cols} columns)"),
            ("Goal", s.goal.text),
            ("Target / task", "none / clustering" if s.is_clustering else f"{d.target} / {d.task_type}"),
            (
                "Primary metric",
                "silhouette and stability" if s.is_clustering else s.goal.metric or "(default)",
            ),
            (
                "Split",
                "none: clustering has no target, so there is no held-out test set; every row was used"
                if s.is_clustering
                else f"{d.split.strategy}: {d.split.n_train} train / {d.split.n_test} held-out test"
                if d.split
                else "n/a",
            ),
            ("Generated", utcnow().strftime("%Y-%m-%d %H:%M UTC")),
        ]
        self.add("table", ["", ""], [[k, v] for k, v in meta])

    def executive_summary(self) -> None:
        self.h2("Executive summary")
        self.add("p", self.prose(self.inp.executive_summary, "executive summary"))
        s = self.s
        fe = self.data.last("final_holdout_evaluation")
        sel = next((e for e in s.experiments if e.selected), None)
        rows: list[list[Any]] = []
        if sel is not None:
            rows.append(["Selected model", sel.model_family])
        dummy = next((e for e in s.experiments if e.model_family == "dummy"), None)
        if fe is not None:
            o = fe.output
            m = o["metric"]
            if dummy is not None and dummy.metrics.get(m) is not None:
                rows.append([f"Baseline (dummy) CV {m}", fmt(dummy.metrics.get(m))])
            rows += [
                [f"Cross-validated {m} (train)", f"{fmt(o['cv_mean'])} +/- {fmt(o['cv_std'])}"],
                [f"Held-out test {m}", fmt(o["test_score"])],
                [
                    "Held-out vs CV",
                    f"{fmt(o['delta'])} ({'within' if o['within_cv_noise'] else 'outside'} two fold standard deviations)",
                ],
            ]
        rows.append(["Critic sign-off", "yes" if s.critic_signoff else "no"])
        self.add("table", ["Key result", "Value"], rows)
        if self.inp.limitations:
            self.add("h3", "Limitations")
            self.add("p", self.prose(self.inp.limitations, "limitations"))
        if self.inp.next_steps:
            self.add("h3", "Suggested next steps")
            self.add("ul", [self.prose(t, "next step") for t in self.inp.next_steps])

    # -- clustering --
    def cluster_summary(self) -> None:
        self.h2("Executive summary")
        self.add("p", self.prose(self.inp.executive_summary, "executive summary"))
        res = self.s.clustering
        rec = self.data.last("recommend_k")
        rows: list[list[Any]] = []
        if rec is not None:
            o = rec.output
            rows.append(["Verdict", o["verdict"]])
            if o["meaningful"]:
                rows += [
                    ["Segments", o["k"]],
                    ["Method", o["algorithm_name"]],
                    ["Separation (silhouette)", fmt(o["silhouette"], 3)],
                    ["Same measure on structure-free data", fmt(o["null_silhouette"], 3)],
                    ["Stability when resampled (1 = identical)", fmt(o["stability"], 3)],
                ]
        rows.append(["Held-out test set", "none (no target)"])
        rows.append(["Critic sign-off", "yes" if self.s.critic_signoff else "no"])
        if res is not None:
            self.add("table", ["Key result", "Value"], rows)
        if self.inp.limitations:
            self.add("h3", "Limitations")
            self.add("p", self.prose(self.inp.limitations, "limitations"))
        if self.inp.next_steps:
            self.add("h3", "Suggested next steps")
            self.add("ul", [self.prose(t, "next step") for t in self.inp.next_steps])

    def choose_k_section(self) -> None:
        self.h2("Choosing the number of segments")
        scores, rec = self.data.last("choose_k"), self.data.last("recommend_k")
        if scores is None or rec is None:
            self.add("note", "The clustering step did not run.")
            return
        prep = self.data.last("cluster_preprocess")
        if prep is not None:
            self.add("p", prep.output["summary"])
        self.add("p", rec.output["reason"])
        self.add(
            "table",
            ["k", "Silhouette", "Structure-free silhouette", "Stability", "Davies-Bouldin", "Calinski-Harabasz",
             "Inertia", "GMM BIC"],
            [
                [r["k"], fmt(r["silhouette"], 3), fmt(r["null_silhouette"], 3), fmt(r["stability"], 2),
                 fmt(r["davies_bouldin"], 3), fmt(r["calinski_harabasz"], 0), fmt(r["inertia"], 0), fmt(r["gmm_bic"], 0)]
                for r in scores.output["rows"]
            ],
        )  # fmt: skip
        self.chart(self.data.last("k_selection_chart"), "figure", "Choosing the number of segments")
        self.findings("model_builder")

    def segments_section(self) -> None:
        self.h2("Segments")
        prof = self.data.last("cluster_profiles")
        res = self.s.clustering
        if res is None or not res.meaningful or prof is None:
            self.add("p", "No meaningful segments: the rows are best treated as one group.")
        else:
            names = {seg.cluster: seg for seg in self.s.segments}
            for c in prof.output["clusters"]:
                seg = names.get(c["cluster"])
                self.add("h3", f"Segment {c['cluster']}: {seg.name if seg else c['headline']}")
                if seg:
                    self.add("p", self.prose(seg.description, f"segment {c['cluster']}"))
                self.add(
                    "table",
                    ["", ""],
                    [["Rows", f"{c['size']} ({c['share']:.1%})"]]
                    + [
                        [
                            d["text"],
                            f"{d['cluster_value']:.1%} against {d['overall_value']:.1%} overall"
                            if d["kind"] == "category"
                            else f"{fmt(d['cluster_value'], 2)} against {fmt(d['overall_value'], 2)} on average",
                        ]
                        for d in c["distinguishing"]
                    ],
                )
            self.chart(
                self.data.last("cluster_scatter"), "figure", "Rows in two dimensions, coloured by segment"
            )
            self.chart(
                self.data.last("profile_heatmap"), "figure", "How each segment differs from the average"
            )
        hdb = self.data.last("cluster_hdbscan")
        if hdb is not None:
            self.add("note", f"Cross-check ({hdb.id}): {hdb.output['summary']}")
        self.findings("explainer")

    def cluster_critic_section(self) -> None:
        self.h2("Critic review")
        self.add("p", "Critic sign-off: " + ("granted." if self.s.critic_signoff else "NOT granted."))
        for r in self.s.reopens:
            self.add(
                "note",
                f"The Critic reopened step {r.step_id} ({r.kind.value}): {self.prose(r.reason, 'reopen reason')}",
            )
        for label, o in (
            ("Number verification", self.data.last("verify_numbers", "critic")),
            ("Clustering checklist", self.data.last("cluster_checklist", "critic")),
        ):
            if o is None:
                continue
            self.add("h3", label)
            self.add(
                "table",
                ["", "Check", "Critical", "Detail"],
                [
                    [
                        "PASS" if c["passed"] else "FAIL",
                        c["title"],
                        "yes" if c["critical"] else "no",
                        c["detail"],
                    ]
                    for c in o.output["checks"]
                ],
            )
        self.findings("critic", "Critic's findings")

    def data_section(self) -> None:
        self.h2("Data issues and decisions")
        self.findings("data_auditor")
        s = self.s
        if s.decisions:
            self.add("h3", "Decisions")
            rows = []
            for d in s.decisions:
                by = "reviewer" if d.agent == "user" else d.agent
                why = (  # a reviewer's reason is quoted verbatim (their words, not LLM prose)
                    f'Reviewer: "{d.rationale}"'
                    if d.agent == "user"
                    else self.prose(d.rationale, f"{d.id} rationale")
                )
                rows.append(
                    [
                        d.id,
                        f"{d.action} {d.column or ''} (by {by})".strip(),
                        d.status,
                        why,
                        ", ".join(f"{e.output_id}.{e.field}" for e in d.evidence),
                    ]
                )
            self.add("table", ["Id", "Decision", "Status", "Why", "Evidence"], rows)
        hr = s.human_review
        if hr is not None and hr.status == "approved":
            n_over = sum(1 for a in hr.actions if a.action == "override")
            self.add(
                "p",
                f"Human review: a reviewer checked {len(hr.decision_ids)} decision(s) before modeling and "
                f"overrode {n_over}.",
            )
        policy_cols = set(s.policy_excluded_columns())
        for d in s.decisions:
            if d.agent == "user" and d.action == "override_keep" and d.column in policy_cols:
                self.add(
                    "alert",
                    f"HUMAN OVERRIDE of the leakage policy: the reviewer kept '{d.column}', which the policy had "
                    f'excluded from tool evidence. Reason given: "{d.rationale}". Scores that use this column may '
                    "be inflated; treat them with caution.",
                )
        self.add("p", f"Columns excluded from modeling: {', '.join(s.excluded_columns()) or 'none'}.")
        pol = [c for c in s.policy_excluded_columns() if c in s.excluded_columns()]
        if pol:
            self.add(
                "note",
                "Excluded automatically by policy (from tool evidence, not an LLM judgement): "
                + ", ".join(pol)
                + ".",
            )
        by_principal = [
            c for c in s.overridden_columns()
            if any(d.agent == "principal" and d.action == "override_keep" and d.column == c for d in s.decisions)
        ]  # fmt: skip
        if by_principal:
            self.add(
                "alert",
                "OVERRIDE: the Principal kept column(s) that policy had excluded: "
                + ", ".join(by_principal)
                + ". See the rationale in the decisions table and treat the results with caution.",
            )
        for w in s.warnings:
            if w.code not in ("LLM_FALLBACK", *RECOVERY_WARNINGS):
                self.add("note", f"Warning [{w.code}]: {w.message}")

    def features_section(self) -> None:
        self.h2("Feature engineering")
        ev = [
            o
            for o in self.data.all("evaluate_feature_set_cv", "feature_engineer")
            if o.output.get("compared")
        ]
        rows = []
        for o in ev:
            x = o.output
            rows.append(
                [
                    x["scored"]["spec_id"],
                    x["compared"]["spec_id"],
                    f"{fmt(x['scored']['mean'])} +/- {fmt(x['scored']['std'])}",
                    f"{fmt(x['compared']['mean'])} +/- {fmt(x['compared']['std'])}",
                    fmt(x.get("gain")),
                    fmt(x.get("se")),
                    "yes" if x.get("beats_compared") else "no",
                ]
            )
        spec_id = (self.s.feature_spec and self._spec_id()) or "?"
        self.add("p", f"Final FeatureSpec: {spec_id}. " + self._spec_text())
        if rows:
            self.add(
                "table",
                [
                    "Candidate spec",
                    "Baseline spec",
                    "Candidate CV",
                    "Baseline CV",
                    "Gain",
                    "1 SE",
                    "Beats baseline by more than 1 SE",
                ],
                rows,
            )
        self.findings("feature_engineer")

    def _spec_id(self) -> str:
        from dsagent.tools.features import FeatureSpec

        return FeatureSpec.model_validate(self.s.feature_spec).spec_id

    def _spec_text(self) -> str:
        from dsagent.tools.features import FeatureSpec

        if not self.s.feature_spec:
            return ""
        spec = FeatureSpec.model_validate(self.s.feature_spec)
        parts = []
        for st in spec.steps:
            d = st.model_dump(exclude={"op"}, exclude_defaults=True)
            parts.append(f"{st.op}({', '.join(f'{k}={v}' for k, v in d.items())})")
        return ("Steps: " + "; ".join(parts) + ".") if parts else "Plain defaults (no extra steps)."

    def models_section(self) -> None:
        self.h2("Model comparison (cross-validation on train)")
        lb = self.data.last("leaderboard")
        if lb is None:
            self.add("note", "No leaderboard was produced.")
            return
        o = lb.output
        rows = [
            [
                r["rank"],
                r["family"] + (" (selected)" if r["ref"] == o["selected_ref"] else ""),
                fmt(r["params"]) if r["params"] else "defaults",
                f"{fmt(r['mean'])} +/- {fmt(r['std'])}",
                fmt(r["train_mean"]),
                "yes" if r["within_one_se_of_best"] else "no",
                fmt(r["fit_seconds"], 1),
            ]
            for r in o["rows"]
        ]
        self.add(
            "table",
            [
                "Rank",
                "Model",
                "Params",
                f"CV {o['metric']} (mean +/- std)",
                "Train",
                "Within 1 SE of best",
                "Fit s",
            ],
            rows,
        )
        self.add("p", f"{o['summary']}")
        self.chart(
            self.data.last("leaderboard_bar"), "figure", "Mean CV score with one-standard-deviation bars"
        )
        self.findings("model_builder", category="model")

    def tuning_section(self) -> None:
        self.h2("Tuning recommendations")
        curves = self.data.all("validation_curve", "model_builder", current_pass=True)
        if not curves:
            self.add("note", "No validation curves were run.")
        for c in curves:
            r = c.output["recommendation"]
            self.add("h3", f"{c.output['family']}: {c.output['param']}")
            self.add("p", r["reason"])
            if c.output.get("notes"):
                self.add("ul", list(c.output["notes"]))
            self.chart(c, "figure", f"Train vs CV {c.output['metric']} as {c.output['param']} varies")
        gap = self.data.last("overfit_gap", current_pass=True)
        if gap is not None:
            self.add("p", f"Overfit check ({gap.id}): {gap.output['explanation']}")
        op = self.data.last("optuna_search", current_pass=True)
        if op is not None:
            o = op.output
            self.add(
                "p", f"Optuna ({op.id}): {o['summary']} Best parameters: {fmt(o['best_params'])}. {o['note']}"
            )
        self.chart(self.data.last("optuna_plots"), "history_figure", "Optuna optimization history")
        self.findings("model_builder", category="tuning")

    def permutation_section(self) -> bool:
        """The fallback explanation, when SHAP did not run."""
        pi = self.data.last("permutation_importance")
        if pi is None:
            return False
        o = pi.output
        self.add("p", o["summary"])
        self.add(
            "table",
            ["Input column", f"Drop in {o['metric']} when shuffled", "Share"],
            [[f["feature"], fmt(f["importance"]), f"{f['share']:.1%}"] for f in o["features"][:10]],
        )
        return True

    def shap_section(self) -> None:
        sg = self.data.last("shap_global")
        if sg is None:
            if self.data.last("permutation_importance") is not None:
                self.h2("What drives the predictions (permutation importance)")
                self.add("note", "SHAP did not run for this model, so permutation importance is shown instead.")
                self.permutation_section()
                self.findings("explainer")
            else:
                self.h2("What drives the predictions (SHAP)")
                self.add("note", "No explanation of the model was produced.")
            return
        self.h2("What drives the predictions (SHAP)")
        o = sg.output
        self.add("p", o["summary"])
        self.add(
            "table",
            ["Feature", "Mean |SHAP|", "Share"],
            [[f["feature"], fmt(f["mean_abs_shap"]), f"{f['share']:.1%}"] for f in o["features"][:10]],
        )
        self.chart(self.data.last("shap_bar"), "figure", "Global feature importance")
        self.chart(
            self.data.last("shap_beeswarm"),
            "figure",
            "Each dot is a row: SHAP value, colored by the feature's value",
        )
        sl = self.data.last("shap_local")
        if sl is not None:
            self.add("p", f"Individual predictions ({sl.id}): {sl.output['summary']}")
        self.findings("explainer")

    def final_section(self) -> None:
        self.h2("Cross-validation vs held-out test")
        fe = self.data.last("final_holdout_evaluation")
        if fe is None:
            self.add("note", "The final evaluation did not run.")
            return
        o = fe.output
        self.add("p", o["summary"])
        self.add(
            "table",
            ["Metric", "CV mean", "CV std", "Held-out test"],
            [[m["metric"], fmt(m["cv_mean"]), fmt(m["cv_std"]), fmt(m["test"])] for m in o["metrics"]],
        )
        self.add("note", o["note"])

    def critic_section(self) -> None:
        self.h2("Critic review (before final evaluation)")
        self.add(
            "note",
            "The Critic reviews the work BEFORE the held-out evaluation, which runs after sign-off. "
            "Its findings below therefore do not refer to the held-out result.",
        )
        s = self.s
        self.add("p", "Critic sign-off: " + ("granted." if s.critic_signoff else "NOT granted."))
        for r in s.reopens:
            self.add(
                "note",
                f"The Critic reopened step {r.step_id} ({r.kind.value}): {self.prose(r.reason, 'reopen reason')}",
            )
        for label, o in (
            ("Number verification", self.data.last("verify_numbers", "critic")),
            (
                "Leakage checklist (before final evaluation)",
                self.data.last(
                    "leakage_checklist",
                    "critic",
                    where=lambda x: x.input.get("stage", "before_final") == "before_final",
                ),
            ),
            (
                "Leakage checklist (after final evaluation)",
                self.data.last(
                    "leakage_checklist", None, where=lambda x: x.input.get("stage") == "after_final"
                ),
            ),
            ("Methodology checklist", self.data.last("methodology_checklist", "critic")),
        ):
            if o is None:
                continue
            self.add("h3", label)
            self.add(
                "table",
                ["", "Check", "Critical", "Detail"],
                [
                    [
                        "PASS" if c["passed"] else "FAIL",
                        c["title"],
                        "yes" if c["critical"] else "no",
                        c["detail"],
                    ]
                    for c in o.output["checks"]
                ],
            )
        self.findings("critic", "Critic's findings (before final evaluation)")

    def recovery_section(self) -> None:
        self.h2("What went wrong and how it was handled")
        rows = recovery_rows(self.s)
        if not rows:
            self.add("p", "Nothing needed handling: no retries, fallbacks, profile switches or skipped steps.")
            return
        self.add("table", ["What", "Step", "Agent", "How it was handled", "Why"], rows)

    def stats_section(self) -> None:
        self.h2("Run statistics")
        s = self.s
        u = s.llm_usage or {}
        secs = (utcnow() - s.created_at).total_seconds()
        toks = int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))
        self.add(
            "table",
            ["", ""],
            [
                [
                    "LLM requests",
                    f"{u.get('requests', 0)} (cache hits {u.get('cache_hits', 0)}, retries {u.get('retries', 0)}, fallbacks {u.get('fallbacks', 0)})",
                ],
                [
                    "Tokens",
                    f"{toks} ({u.get('prompt_tokens', 0)} prompt + {u.get('completion_tokens', 0)} completion)",
                ],
                ["Estimated cost", f"${float(u.get('cost_usd', 0.0)):.4f}"],
                ["Runtime (to this report)", f"{secs:.0f} s"],
                ["Graph steps", s.graph_steps],
                ["Tool calls", len(s.tool_calls)],
            ],
        )
        by_role = u.get("by_role") or {}
        if by_role:
            self.add("h3", "Tokens per agent")
            self.add(
                "table",
                ["Agent", "Requests", "Prompt", "Completion", "Total", "Cost USD"],
                [
                    [
                        r,
                        int(b["requests"]),
                        int(b["prompt_tokens"]),
                        int(b["completion_tokens"]),
                        int(b["tokens"]),
                        f"{b['cost_usd']:.4f}",
                    ]
                    for r, b in by_role.items()
                ],
            )
        by_profile = u.get("by_profile") or {}
        if by_profile:
            self.add("h3", "Provider split")
            by_model = u.get("by_model") or {}
            self.add(
                "table",
                ["Profile", "Requests", "Tokens", "Cost USD"],
                [
                    [p, int(b["requests"]), int(b["tokens"]), f"{b['cost_usd']:.4f}"]
                    for p, b in by_profile.items()
                ],
            )
            if by_model:
                self.add("ul", [f"{m}: {b['requests']} request(s)" for m, b in by_model.items()])
        fb = [w for w in s.warnings if w.code == "LLM_FALLBACK"]
        self.add("h3", "Fallbacks")
        self.add("ul", [w.message for w in fb] or ["none"])


# ---- renderers ------------------------------------------------------------------------------------------
CSS = """
:root{--bg:#fff;--fg:#1f2933;--muted:#52606d;--line:#d9e2ec;--card:#f5f7fa;--accent:@BLUE@;--bad:@VERMILLION@;--ok:@GREEN@}
@media (prefers-color-scheme:dark){:root{--bg:#10151b;--fg:#e4e7eb;--muted:#9aa5b1;--line:#2d3947;--card:#18212b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.9rem;margin:.2em 0 .6em}
h2{font-size:1.35rem;margin:2em 0 .6em;padding-bottom:.25em;border-bottom:2px solid var(--line)}h3{font-size:1.05rem;margin:1.3em 0 .4em}
table{border-collapse:collapse;width:100%;margin:.6em 0 1em;font-size:.9rem;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}th{background:var(--card)}
.note{color:var(--muted);font-size:.9rem}.chart{margin:1em 0}.cap{color:var(--muted);font-size:.85rem;margin-top:-.4em}
.finding{border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:6px;padding:8px 12px;margin:.6em 0;background:var(--card)}
.finding.critical,.finding.high{border-left-color:var(--bad)}.finding .meta{color:var(--muted);font-size:.78rem}
.sev{font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;margin-right:6px}
.PASS{color:var(--ok);font-weight:700}.FAIL{color:var(--bad);font-weight:700}
.alert{border:2px solid var(--bad);border-left-width:6px;border-radius:6px;padding:9px 13px;margin:.8em 0;color:var(--bad);font-weight:600;background:color-mix(in srgb,var(--bad) 8%,transparent)}
"""


CSS = (  # the colors come from the one chart palette (dsagent.tools.charts), not from here
    CSS.replace("@BLUE@", PALETTE["blue"])
    .replace("@VERMILLION@", PALETTE["vermillion"])
    .replace("@GREEN@", PALETTE["green"])
)


def _html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "" if not any(headers) else "<tr>" + "".join(f"<th>{_esc(h)}</th>" for h in headers) + "</tr>"
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{c}">{_esc(c)}</td>' if c in ("PASS", "FAIL") else f"<td>{_esc(c)}</td>" for c in r
        )
        + "</tr>"
        for r in rows
    )
    return f"<table>{head}{body}</table>"


def render_html(blocks: list[Block], title: str, plotly_js: str | None, plotly_version: str = "") -> str:
    out: list[str] = []
    scripts: list[str] = []
    for i, b in enumerate(blocks):
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            out.append(f"<{kind}>{_esc(b[1])}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{_esc(b[1])}</p>")
        elif kind == "note":
            out.append(f'<p class="note">{_esc(b[1])}</p>')
        elif kind == "alert":
            out.append(f'<div class="alert">{_esc(b[1])}</div>')
        elif kind == "ul":
            out.append("<ul>" + "".join(f"<li>{_esc(x)}</li>" for x in b[1]) + "</ul>")
        elif kind == "table":
            out.append(_html_table(b[1], b[2]))
        elif kind == "finding":
            _, sev, ttl, det, meta = b
            out.append(
                f'<div class="finding {_esc(sev)}"><span class="sev">{_esc(sev)}</span><strong>{_esc(ttl)}</strong>'
                f'<div>{_esc(det)}</div><div class="meta">{_esc(meta)}</div></div>'
            )
        elif kind == "chart":
            _, name, fig, cap = b
            div = f"chart-{i}"
            out.append(f'<div class="chart" id="{div}"></div><div class="cap">{_esc(cap)}</div>')
            payload = json.dumps(fig).replace("</", "<\\/")
            scripts.append(
                f'(function(){{var f={payload};Plotly.newPlot("{div}",f.data,f.layout,{{responsive:true}});}})();'
            )
    lib = (
        ""
        if not scripts
        else f"<script>{plotly_js}</script>"
        if plotly_js
        else f'<script src="https://cdn.plot.ly/plotly-{plotly_version}.min.js"></script>'
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_esc(title)}</title><style>{CSS}</style></head><body><main>"
        + "\n".join(out)
        + f"</main>{lib}<script>{''.join(scripts)}</script></body></html>"
    )


def render_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2", "h3"):
            out.append(f"{'#' * int(kind[1])} {b[1]}\n")
        elif kind == "p":
            out.append(f"{b[1]}\n")
        elif kind == "note":
            out.append(f"*{b[1]}*\n")
        elif kind == "alert":
            out.append(f"> **⚠ {b[1]}**\n")
        elif kind == "ul":
            out.append("\n".join(f"- {x}" for x in b[1]) + "\n")
        elif kind == "table":
            headers, rows = b[1], b[2]
            hdr = headers if any(headers) else [f"c{i + 1}" for i in range(len(headers))]
            if not any(headers):
                hdr = [" "] * len(headers)
            out.append("| " + " | ".join(_md_cell(h) for h in hdr) + " |")
            out.append("|" + "|".join("---" for _ in hdr) + "|")
            out += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
            out.append("")
        elif kind == "finding":
            _, sev, ttl, det, meta = b
            out.append(f"> **[{sev.upper()}] {ttl}**  \n> {det}  \n> *{meta}*\n")
        elif kind == "chart":
            _, name, _fig, cap = b
            out.append(f"Chart: {cap} - open [artifacts/{name}.html](artifacts/{name}.html)\n")
    return "\n".join(out)


def _save_charts(builder: _Builder) -> int:
    import plotly.graph_objects as go

    paths = builder.paths
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name, fig in builder.charts.items():
        (paths.artifacts_dir / f"{name}.json").write_text(json.dumps(fig), encoding="utf-8")
        go.Figure(fig).write_html(paths.artifacts_dir / f"{name}.html", include_plotlyjs="cdn")
        tool_name, oid = builder.chart_src[name]
        for ext, mime in (("json", "application/json"), ("html", "text/html")):
            builder.s.artifacts.append(
                Artifact(
                    id=f"{name}.{ext}",
                    kind="chart",
                    path=f"artifacts/{name}.{ext}",
                    mime=mime,
                    produced_by=tool_name,
                    output_id=oid,
                )
            )
    return len(builder.charts)


def build_report(state: RunState, paths: RunPaths, inp: RenderReportInput) -> tuple[str, str, _Builder]:
    """(html, markdown, builder). Raises ``ReportError`` on an unresolved ref or a bare number in LLM prose."""
    b = _Builder(state, paths, inp)
    b.build()
    from plotly.offline import get_plotlyjs, get_plotlyjs_version

    plotly_js = get_plotlyjs() if inp.inline_plotly else None
    title = f"Report - {state.goal.text[:60]}"
    html_text = render_html(b.blocks, title, plotly_js, get_plotlyjs_version())
    return html_text, render_markdown(b.blocks), b


@tool()
def render_report(ctx: ToolContext, inp: RenderReportInput) -> RenderReportOutput:
    """Fill the report template from the run's saved tool outputs and write ``report.html`` and ``report.md``.

    LLM prose (the executive summary and every finding / decision) must resolve its ``{{ref:...}}``
    placeholders and contain no bare numbers, or rendering fails and nothing is written.
    """
    if ctx.state is None or ctx.paths is None:
        raise RuntimeError("render_report needs a persisted run (ToolContext.from_run).")
    state, paths = ctx.state, ctx.paths
    html_text, md_text, builder = build_report(state, paths, inp)
    n_charts = _save_charts(builder)
    (paths.dir / "report.html").write_text(html_text, encoding="utf-8")
    (paths.dir / "report.md").write_text(md_text, encoding="utf-8")
    for fname, mime in (("report.html", "text/html"), ("report.md", "text/markdown")):
        state.artifacts.append(
            Artifact(id=fname, kind="report", path=fname, mime=mime, produced_by="render_report")
        )
    return RenderReportOutput(
        summary=f"Wrote report.html and report.md ({builder.n_sections} sections, {n_charts} charts, "
        f"{builder.n_refs} references resolved).",
        html_path="report.html",
        md_path="report.md",
        n_refs_resolved=builder.n_refs,
        n_charts=n_charts,
        n_sections=builder.n_sections,
    )
