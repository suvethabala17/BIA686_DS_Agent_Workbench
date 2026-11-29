"""A scripted fake LLM for the WHOLE pipeline (no network, no real provider).

``PipelineBrain`` plays every agent. Which agent is speaking is read from the ``submit_*`` tool offered in the
request; what it does next depends on how many assistant messages the conversation already holds, and every
output id / field it cites is read from the real tool results in the conversation, so each reference points at
a genuine saved output. Behaviour can be bent with constructor arguments to plant mistakes (see the tests).
"""

from __future__ import annotations

import json
import re
from typing import Any

from tests.agents.conftest import offered_tools, reply

GOAL = "predict which customers will churn"
LEAK = "churn_risk_score"
OUTPUT_ID = re.compile(r'"output_id":"([a-z_]+-\d+)"')

# small, fast settings for the tool calls the fake makes
CURVES = {
    "n_estimators": [25, 50, 100],
    "max_depth": [2, 3, 4],
    "num_leaves": [4, 8, 16],
}


def n_assistant(kw: dict[str, Any]) -> int:
    return sum(1 for m in kw["messages"] if m["role"] == "assistant")


def output_ids(kw: dict[str, Any], tool: str) -> list[str]:
    """Output ids of ``tool`` seen in the conversation (also in shrunk old results), oldest first."""
    seen: list[str] = []
    for m in kw["messages"]:
        if m["role"] == "tool" or m is kw["messages"][1]:  # tool results, or results shown in the task
            for oid in OUTPUT_ID.findall(m["content"]):
                if oid.startswith(tool + "-") and oid not in seen:
                    seen.append(oid)
    return seen


def last_output(kw: dict[str, Any], tool: str) -> str:
    ids = output_ids(kw, tool)
    assert ids, f"no {tool} output in the conversation"
    return ids[-1]


def user_text(kw: dict[str, Any]) -> str:
    return kw["messages"][1]["content"]


class PipelineBrain:
    """Callable stand-in for ``litellm.completion``.

    ``critic``: list of verdict dicts, consumed one per critique turn attempt (default: sign off).
    ``fe``: "best" keeps the first candidate that beat the baseline (else baseline), "baseline" keeps the
    baseline, "sneak_leak" first proposes a spec whose ratio reads the leaked column.
    ``review``: "exclude" (default) excludes the leaked column; "keep" tries keep_column (policy refuses it);
    "none" records no decision at all; "override" records an explicit override_keep (the only way to keep it).
    ``leak_severity``: the severity the LLM writes on the leakage finding (the tool says critical; an LLM may
    under-label it, as in the Phase 4 temporal_default failure).
    """

    def __init__(
        self,
        *,
        critic: list[dict] | None = None,
        fe: str = "best",
        review: str = "exclude",
        plan_steps: list[str] | None = None,
        target: str = "churned",
        leak: str = LEAK,
        leak_severity: str = "critical",
        contradict: bool = False,
    ) -> None:
        self.contradict = contradict  # first submissions claim the recall target was "not verified" (the bug)
        self.critic_plan = list(critic or [])
        self.leak_severity = leak_severity
        self.fe, self.review_mode = fe, review
        self.plan_steps = plan_steps or ["modeling"]
        self.target, self.leak = target, leak
        self.requests: list[dict[str, Any]] = []
        self.turns: list[str] = []  # the submit tool of each REQUEST, in order
        self.turn_starts: list[str] = []  # the submit tool of each agent TURN (a turn = several requests)
        self.critic_calls = 0

    @property
    def exhausted(self) -> bool:
        return True

    # ---- entry point ----
    def __call__(self, **kw: Any) -> dict:
        self.requests.append(kw)
        names = offered_tools(kw)
        submit = next((n for n in names if n.startswith("submit_")), "")
        self.turns.append(submit)
        if n_assistant(kw) == 0:
            self.turn_starts.append(submit)
        handler = {
            "submit_plan": self.plan,
            "submit_audit": self.audit,
            "submit_review": self.review,
            "submit_features": self.features,
            "submit_modeling": self.modeling,
            "submit_tuning": self.tuning,
            "submit_explanation": self.explain,
            "submit_critique": self.critique,
            "submit_report_text": self.report,
        }[submit]
        return handler(kw, names)

    # ---- principal ----
    def plan(self, kw, names):
        n = n_assistant(kw)
        if n == 0:
            return reply(("suggest_targets", {"goal_text": GOAL}))
        if n == 1:
            return reply(("detect_task_type", {"target": self.target}))
        if n == 2:
            return reply(("list_metrics_for_task", {"task_type": "binary"}))
        return reply(
            (
                "submit_plan",
                {
                    "target": self.target,
                    "metric": "roc_auc",
                    "steps": [{"kind": k, "rationale": "needed"} for k in self.plan_steps],
                    "questions": [],
                },
            )
        )

    # ---- data auditor ----
    def audit(self, kw, names):
        # the standard tools ran in code; their results (with output ids) are in the task
        if "STEP profile" in user_text(kw):
            oid = last_output(kw, "target_distribution")
            return reply(
                (
                    "submit_audit",
                    {
                        "findings": [
                            {
                                "category": "profile",
                                "severity": "info",
                                "title": "Target balance",
                                "detail": f"Class balance: {{{{ref:{oid}.summary}}}}",
                                "columns": [self.target],
                                "evidence": [{"output_id": oid, "field": "summary"}],
                            }
                        ]
                    },
                )
            )
        oid = last_output(kw, "single_feature_leakage_screen")
        sel = f"issues[columns={self.leak}]"
        return reply(
            (
                "submit_audit",
                {
                    "findings": [
                        {
                            "category": "leakage",
                            "severity": self.leak_severity,
                            "title": f"{self.leak} leaks the target",
                            "detail": f"Alone it scores {{{{ref:{oid}.{sel}.metrics.cv_score}}}} against chance "
                            f"{{{{ref:{oid}.{sel}.metrics.chance}}}}.",
                            "columns": [self.leak],
                            "evidence": [{"output_id": oid, "field": sel}],
                        }
                    ]
                },
            )
        )

    def review(self, kw, names):
        if self.review_mode == "none":
            return reply(("submit_review", {"decisions": []}))
        oid = re.search(r"single_feature_leakage_screen-\d+", user_text(kw)).group(0)
        action = {"exclude": "exclude_column", "override": "override_keep"}.get(
            self.review_mode, "keep_column"
        )
        why = (
            "Critical leakage flag: one column nearly equals the target."
            if action != "override_keep"
            else "The data owner confirmed this column is known before the outcome, so keep it as a feature."
        )
        return reply(
            (
                "submit_review",
                {
                    "decisions": [
                        {
                            "action": action,
                            "column": self.leak,
                            "rationale": why,
                            "finding_ids": ["F2"],
                            "evidence": [
                                {"output_id": oid, "field": f"issues[columns={self.leak}].metrics.cv_score"}
                            ],
                        }
                    ]
                },
            )
        )

    # ---- feature engineer ----
    def features(self, kw, names):
        n = n_assistant(kw)
        ratio = {"steps": [{"op": "ratio", "numerator": "monthly_charges", "denominator": "tenure_months"}]}
        logs = {"steps": [{"op": "log", "columns": ["monthly_charges"]}]}
        sneaky = {"steps": [{"op": "ratio", "numerator": self.leak, "denominator": "tenure_months"}]}
        if n == 0:
            if self.fe == "sneak_leak":
                return reply(("evaluate_feature_set_cv", {"spec": sneaky}))
            return reply(
                ("evaluate_feature_set_cv", {"spec": ratio}),
                ("evaluate_feature_set_cv", {"spec": logs}),
            )
        if self.fe == "sneak_leak" and n == 1:  # the hook rejected it: now propose a clean one
            return reply(("evaluate_feature_set_cv", {"spec": ratio}))
        evals = [
            json.loads(m["content"])
            for m in kw["messages"]
            if m["role"] == "tool" and m["content"].startswith("{")
        ]
        evals = [e for e in evals if str(e.get("output_id", "")).startswith("evaluate_feature_set_cv-")]
        oid = evals[-1]["output_id"] if evals else last_output(kw, "evaluate_feature_set_cv")
        chosen = None
        if self.fe in ("best", "sneak_leak"):
            for e in evals:
                if e.get("beats_compared") is True:
                    chosen = e["scored"]["spec_id"]
        findings = [
            {
                "category": "feature",
                "severity": "info",
                "title": "Feature set comparison",
                "detail": f"Verdict: {{{{ref:{oid}.verdict}}}}",
                "columns": [],
                "evidence": [{"output_id": oid, "field": "verdict"}],
            }
        ]
        if self.contradict and not self.rejected(kw):
            findings.append(
                {
                    "severity": "medium",
                    "title": "Baseline spec kept",
                    "detail": "Neither candidate beat the baseline, and the recall target was not checked by these "
                    "tools.",
                    "evidence": [{"output_id": oid, "field": "verdict"}],
                }
            )
        return reply(("submit_features", {"chosen_spec_id": chosen, "findings": findings}))

    # ---- model builder ----
    def rejected(self, kw) -> bool:
        """The previous submission was sent back by a validator."""
        return any(m["role"] == "tool" and "was rejected" in m["content"] for m in kw["messages"][-2:])

    def decision_findings(self, kw) -> list[dict]:
        """A finding citing the threshold / calibration outputs run on the selected model (the required one), or,
        in ``contradict`` mode on the first try, the bug being reproduced: claiming the target was not verified
        while those very outputs are in the task."""
        thr, cal = output_ids(kw, "threshold_analysis"), output_ids(kw, "calibration_check")
        if not thr and not cal:
            return []
        if self.contradict and not self.rejected(kw):
            lb = last_output(kw, "leaderboard")
            return [
                {
                    "severity": "medium",
                    "title": "Recall floor has not been verified for the selected model",
                    "detail": "The battery optimizes roc_auc only and reports no recall at a threshold, so the "
                    "requirement to keep recall above the stated floor is unchecked.",
                    "evidence": [{"output_id": lb, "field": "selected_family"}],
                }
            ]
        ev = [{"output_id": o, "field": "summary"} for o in thr[-1:] + cal[-1:]]
        detail = []
        if thr:
            t = thr[-1]
            detail.append(
                f"Suggested threshold {{{{ref:{t}.recommended.threshold}}}}: recall "
                f"{{{{ref:{t}.recommended.recall|pct}}}}, precision {{{{ref:{t}.recommended.precision|pct}}}}."
            )
        if cal:
            detail.append(f"Calibration: {{{{ref:{cal[-1]}.verdict}}}}.")
        return [{"severity": "info", "title": "Goal target and calibration", "detail": " ".join(detail), "evidence": ev}]

    def modeling(self, kw, names):
        # the battery ran in code; its results are in the task
        lb, gap = last_output(kw, "leaderboard"), last_output(kw, "overfit_gap")
        return reply(
            (
                "submit_modeling",
                {
                    "findings": self.decision_findings(kw) + [
                        {
                            "category": "model",
                            "severity": "info",
                            "title": "Model comparison",
                            "detail": f"{{{{ref:{lb}.selected_family}}}} is carried forward; it beats the dummy baseline "
                            f"by {{{{ref:{lb}.best_margin_over_dummy}}}}.",
                            "columns": [],
                            "evidence": [{"output_id": lb, "field": "selected_family"}],
                        },
                        {
                            "category": "model",
                            "severity": "info",
                            "title": "Overfitting check",
                            "detail": f"Overfit severity of the selected model: {{{{ref:{gap}.severity}}}}.",
                            "columns": [],
                            "evidence": [{"output_id": gap, "field": "severity"}],
                        },
                    ]
                },
            )
        )

    def tuning(self, kw, names):
        vc, gap = output_ids(kw, "validation_curve")[0], last_output(kw, "overfit_gap")
        op = last_output(kw, "optuna_search")
        return reply(
            (
                "submit_tuning",
                {
                    "findings": self.decision_findings(kw) + [
                        {
                            "category": "tuning",
                            "severity": "info",
                            "title": "Tuning recommendation",
                            "detail": f"Recommended {{{{ref:{vc}.param}}}} is {{{{ref:{vc}.recommendation.recommended_value}}}}.",
                            "columns": [],
                            "evidence": [{"output_id": vc, "field": "recommendation"}],
                        },
                        {
                            "category": "tuning",
                            "severity": "info",
                            "title": "Optuna search",
                            "detail": f"Search result: {{{{ref:{op}.summary}}}} Overfit: {{{{ref:{gap}.severity}}}}.",
                            "columns": [],
                            "evidence": [{"output_id": op, "field": "best_cv_mean"}],
                        },
                    ]
                },
            )
        )

    # ---- explainer ----
    def explain(self, kw, names):
        sg = last_output(kw, "shap_global")
        return reply(
            (
                "submit_explanation",
                {
                    "findings": [
                        {
                            "category": "explain",
                            "severity": "info",
                            "title": "What drives churn",
                            "detail": f"The most important feature is {{{{ref:{sg}.top_feature}}}}, carrying "
                            f"{{{{ref:{sg}.features[0].share}}}} of the total importance.",
                            "columns": [],
                            "evidence": [{"output_id": sg, "field": "features[0]"}],
                        }
                    ]
                },
            )
        )

    # ---- critic ----
    def critique(self, kw, names):
        self.critic_calls += 1
        mc = re.search(r'"methodology_checklist":\{"output_id":"([a-z_]+-\d+)"', user_text(kw)).group(1)
        verdict = self.critic_plan.pop(0) if self.critic_plan else {"verdict": "sign_off"}
        v = {"reason": "", "reopen_step": None, **verdict}
        v["findings"] = [
            {
                "category": "critique",
                "severity": "info",
                "title": "Methodology review",
                "detail": f"Baseline check: {{{{ref:{mc}.checks[id=baseline_beaten].detail}}}}",
                "columns": [],
                "evidence": [{"output_id": mc, "field": "checks"}],
            }
        ]
        if "USER-STATED TARGETS" in user_text(kw):
            if self.contradict and not self.rejected(kw):  # the reported bug: "not covered by any checklist"
                v["findings"].append(
                    {
                        "severity": "medium",
                        "title": "Recall target is not covered by any checklist",
                        "detail": "The user's recall requirement is not verified by any of the three checklists.",
                        "evidence": [{"output_id": mc, "field": "summary"}],
                    }
                )
            else:
                v["findings"].append(
                    {
                        "severity": "info",
                        "title": "User-stated target",
                        "detail": f"{{{{ref:{mc}.checks[id=goal_targets_met].detail}}}}",
                        "evidence": [{"output_id": mc, "field": "checks[id=goal_targets_met].detail"}],
                    }
                )
        return reply(("submit_critique", v))

    # ---- principal: report text ----
    def report(self, kw, names):
        text = user_text(kw)
        ph = {}
        for line in text.splitlines():
            m = re.match(r"- (.+?): (\{\{ref:[^}]+\}\})", line)
            if m:
                ph[m.group(1)] = m.group(2)
        summary = (
            f"The {ph['selected model family']} model, scored by {ph['primary metric']}, reached "
            f"{ph['cross-validated score (train)']} in cross-validation and {ph['held-out test score']} on the "
            f"held-out test split."
        )
        return reply(
            (
                "submit_report_text",
                {
                    "executive_summary": summary,
                    "limitations": f"The test score differs from CV by {ph['test minus CV']}.",
                    "next_steps": ["Review the excluded column with the data owner."],
                },
            )
        )
