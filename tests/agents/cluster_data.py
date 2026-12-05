"""Small planted data and a scripted fake LLM for the clustering path (no network, no real provider)."""

from __future__ import annotations

import json
import re

import numpy as np
import polars as pl

from tests.agents.conftest import reply
from tests.agents.fakes import PipelineBrain, last_output, user_text


def blobs_csv(path, n: int = 120, seed: int = 0):
    """Three well separated groups of customers, with an ID and a constant column."""
    rng = np.random.default_rng(seed)
    centres = np.array([[20.0, 2.0], [60.0, 12.0], [100.0, 4.0]])
    x = np.vstack([c + rng.normal(0, [3.0, 0.6], (n, 2)) for c in centres])
    pl.DataFrame(
        {
            "customer_id": [f"C{v}" for v in range(100000, 100000 + len(x))],
            "spend": x[:, 0].round(2),
            "visits": x[:, 1].round(2),
            "plan": np.repeat(["basic", "plus", "premium"], n),
            "currency": ["EUR"] * len(x),
        }
    ).sample(fraction=1.0, shuffle=True, seed=1).write_csv(path)
    return path


def _finding(category: str, title: str, detail: str, oid: str, field: str) -> dict:
    return {"category": category, "severity": "info", "title": title, "detail": detail, "columns": [],
            "evidence": [{"output_id": oid, "field": field}]}  # fmt: skip


class ClusterBrain(PipelineBrain):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.prompts: list[str] = []

    def __call__(self, **kw):
        self.prompts.append(json.dumps(kw["messages"]))
        submit = next(
            (
                t["function"]["name"]
                for t in kw.get("tools", [])
                if t["function"]["name"].startswith("submit_")
            ),
            "",
        )
        if submit == "submit_clustering":
            self.turns.append(submit)
            oid = re.search(r'"output_id":"(recommend_k-\d+)"', user_text(kw)).group(1)
            return reply(("submit_clustering", {"findings": [
                _finding("model", "Segments found", f"{{{{ref:{oid}.reason}}}}", oid, "reason")]}))  # fmt: skip
        return super().__call__(**kw)

    def plan(self, kw, names):
        return reply(("submit_plan", {"target": None, "metric": None, "questions": [],
                                      "steps": [{"kind": "cluster", "rationale": "group the rows"}]}))  # fmt: skip

    def audit(self, kw, names):
        tool = "profile_dataset" if "STEP profile" in user_text(kw) else "id_like_columns"
        oid = last_output(kw, tool)
        category = "profile" if tool == "profile_dataset" else "quality"
        return reply(("submit_audit", {"findings": [
            _finding(category, f"Audit of {category}", f"{{{{ref:{oid}.summary}}}}", oid, "summary")]}))  # fmt: skip

    def review(self, kw, names):
        return reply(("submit_review", {"decisions": []}))

    def explain(self, kw, names):
        oid = re.search(r"cluster_profiles-\d+", user_text(kw)).group(0)
        clusters = sorted({int(c) for c in re.findall(r'"cluster":(\d+)', user_text(kw))})
        words = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
        segments = [
            {"cluster": c, "name": f"{words[c - 1]} shoppers",
             "description": f"They are {{{{ref:{oid}.clusters[cluster={c}].share|pct}}}} of the customers.",
             "evidence": [{"output_id": oid, "field": f"clusters[cluster={c}].share"}]}
            for c in clusters
        ]  # fmt: skip
        return reply(("submit_explanation", {"segments": segments, "findings": [
            _finding("explain", "What the segments are", f"{{{{ref:{oid}.summary}}}}", oid, "summary")]}))  # fmt: skip

    def critique(self, kw, names):
        oid = re.search(r'"cluster_checklist":\{"output_id":"([a-z_]+-\d+)"', user_text(kw)).group(1)
        return reply(("submit_critique", {"verdict": "sign_off", "reason": "", "reopen_step": None, "findings": [
            _finding("critique", "Clustering review", f"{{{{ref:{oid}.summary}}}}", oid, "summary")]}))  # fmt: skip

    def report(self, kw, names):
        k = re.search(r"- number of segments: (\{\{ref:[^}]+\}\})", user_text(kw)).group(1)
        return reply(("submit_report_text", {"executive_summary": f"The customers form {k} segments.",
                                             "limitations": "Segments describe similarity, not causes.",
                                             "next_steps": ["Check the segments with the sales team."]}))  # fmt: skip
