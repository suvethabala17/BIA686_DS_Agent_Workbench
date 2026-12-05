"""Phase 9 evaluation: the full clustering path on the benchmarks with planted structure.

Scored against the manifest's ground truth: the chosen number of segments against the planted one, the adjusted
Rand index of the saved model's assignments against the planted segment of every row (the labels file is never
uploaded), and, for the dataset with no real clusters, whether the run says "no meaningful clusters"."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import adjusted_rand_score

from dsagent.agents.graph import run_agents
from dsagent.core.paths import RunPaths
from dsagent.core.splitting import load_train
from dsagent.core.state import RunState
from dsagent.evals.benchmarks import BenchmarkSpec, Manifest, load_manifest
from dsagent.llm import LLMAdapter, load_llm_config
from dsagent.tools.features import to_model_frame
from dsagent.tools.scoring import MODEL_DIR, load_card, load_pipeline

logger = logging.getLogger("dsagent.evals.clustering")

ARI_GOOD = 0.8


class ClusterScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str
    dataset: str
    true_k: int | None  # None: no real clusters
    chosen_k: int | None  # None: reported "no meaningful clusters"
    algorithm: str | None = None
    k_correct: bool
    ari: float | None = None
    reports_no_structure: bool
    correct: bool
    completed: bool
    signed_off: bool = False
    segments_named: int = 0
    cost_usd: float = 0.0
    llm_requests: int = 0
    seconds: float = 0.0
    note: str = ""


def score_cluster_run(
    state: RunState, runs_root: str | Path, spec: BenchmarkSpec, data_dir: str | Path, *, profile: str
) -> ClusterScore:
    c = state.clustering
    usage = state.llm_usage or {}
    chosen = c.k if c and c.meaningful else None
    none_found = bool(c and not c.meaningful)
    ari = None
    paths = RunPaths.for_run(state.run_id, runs_root)
    if chosen is not None and spec.labels_file:
        card = load_card(paths.dir / MODEL_DIR)
        frame = load_train(state, runs_root)
        X = to_model_frame(
            frame, [f.name for f in card.features], {f.name: f.semantic_type for f in card.features}
        )
        truth = pl.read_csv(Path(data_dir) / spec.labels_file)["segment"].to_numpy()
        predicted = load_pipeline(paths.dir / MODEL_DIR).predict(X)
        if len(truth) == len(predicted):
            ari = float(adjusted_rand_score(truth, predicted))
    k_correct = c is not None and chosen == spec.true_k
    completed = bool(state.plan and all(s.status == "done" for s in state.plan.steps))
    correct = k_correct and (none_found if spec.true_k is None else ari is not None and ari >= ARI_GOOD)
    return ClusterScore(
        profile=profile,
        dataset=spec.name,
        true_k=spec.true_k,
        chosen_k=chosen,
        algorithm=c.algorithm if c else None,
        k_correct=k_correct,
        ari=ari,
        reports_no_structure=none_found,
        correct=correct,
        completed=completed,
        signed_off=bool(state.critic_signoff),
        segments_named=len(state.segments),
        cost_usd=float(usage.get("cost_usd", 0.0)),
        llm_requests=int(usage.get("requests", 0)),
        note="" if completed else (state.stop_reason or "did not finish"),
    )


def evaluate(
    profiles: list[str], data_dir: str | Path, out_dir: str | Path, *, max_usd: float = 0.5,
    manifest: Manifest | None = None, llm: LLMAdapter | None = None, limits=None,
) -> list[ClusterScore]:  # fmt: skip
    """Run every clustering benchmark with every profile; stop before a run once ``max_usd`` has been spent."""
    manifest = manifest or load_manifest(data_dir)
    out_dir = Path(out_dir)
    scores: list[ClusterScore] = []
    spent = 0.0
    for profile in profiles:
        for spec in manifest.clustering():
            if spent >= max_usd:
                logger.warning("budget of $%.2f reached; skipping %s / %s", max_usd, profile, spec.name)
                continue
            cfg = load_llm_config()
            cfg.active_profile, cfg.fallback_order = profile, [profile]  # a result belongs to one profile
            adapter = llm
            if adapter is None and not cfg.profiles[profile].is_offline_recipe:
                adapter = LLMAdapter(cfg, enable_cache=False)
            t = time.perf_counter()
            res = run_agents(
                Path(data_dir) / spec.file, spec.goal or "group the rows into segments", task="clustering",
                profile=profile, llm=adapter, runs_root=out_dir / "runs", run_id=f"{profile}-{spec.name}",
                limits=limits, enable_cache=False,
            )  # fmt: skip
            score = score_cluster_run(res.state, out_dir / "runs", spec, data_dir, profile=profile)
            score.seconds = round(time.perf_counter() - t, 1)
            spent += score.cost_usd
            scores.append(score)
    return scores


def markdown(scores: list[ClusterScore]) -> str:
    def k(v: int | None) -> str:
        return "no clusters" if v is None else str(v)

    lines = [
        "# Clustering evaluation (Phase 9)",
        "",
        "| Profile | Dataset | True k | Chosen k | ARI | Correct | Critic sign-off | Segments named | Cost (USD) | Seconds |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        ari = "n/a" if s.ari is None else f"{s.ari:.3f}"
        lines.append(
            f"| {s.profile} | {s.dataset} | {k(s.true_k)} | {k(s.chosen_k) if s.completed or s.chosen_k else 'not finished'} "
            f"| {ari} | {'yes' if s.correct else 'NO'} | {'yes' if s.signed_off else 'no'} | {s.segments_named} "
            f"| {s.cost_usd:.4f} | {s.seconds:.0f} |"
        )
    total = sum(s.cost_usd for s in scores)
    lines += [
        "",
        f"Correct: {sum(s.correct for s in scores)} of {len(scores)}. Total cost: ${total:.4f}.",
        "",
    ]
    notes = [f"- {s.profile} / {s.dataset}: {s.note}" for s in scores if s.note]
    return "\n".join(lines + notes) + "\n"
