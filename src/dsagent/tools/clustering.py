"""Unsupervised clustering tools (Phase 9). Deterministic and seeded; no LLM, no target.

Pipeline: ``cluster_preprocess`` (scale numbers, encode categories, leave out identifiers / constants /
dates /
free text and every column the run excluded) -> ``choose_k`` (k = 2..10: silhouette, Davies-Bouldin,
Calinski-Harabasz, inertia, GMM BIC, bootstrap stability and a "no structure" reference) ->
``recommend_k`` (the
rule below) -> ``cluster_kmeans`` / ``cluster_gmm`` / ``cluster_hdbscan`` -> ``cluster_profiles`` and
``embedding_2d`` -> charts.

The rule (``apply_k_rule``): a k is *eligible* when its clusters are stable under resampling (mean
adjusted Rand
index), clearly better separated than the same data with its structure destroyed (silhouette minus the null
silhouette), above a small silhouette floor, and without a tiny cluster. Among eligible k the SMALLEST
one within
``tolerance`` of the best eligible silhouette wins. No eligible k means "no meaningful clusters" -
k-means will
always cut data into k pieces, so the absence of structure has to be tested, not assumed away.

The null reference is the stricter (higher) of two: every column shuffled independently (keeps each column's
shape, destroys relations between columns) and one Gaussian blob with the same covariance.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from pydantic import Field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dsagent.core.context import ToolContext
from dsagent.core.outputs import ToolInput, ToolOutput, finite, load_output, tool
from dsagent.tools.charts import CATEGORICAL, DIVERGING, NEUTRALS, PRIMARY, ChartOutput, _layout, fig_json
from dsagent.tools.common import Row
from dsagent.tools.features import feature_names, to_model_frame

logger = logging.getLogger("dsagent.tools.clustering")

MAX_CATEGORIES = 20
CATEGORY_WEIGHT = 0.7071  # a differing category then counts like a squared distance of one standard deviation
SKEW_LOG_THRESHOLD = 2.0
EVAL_SAMPLE = 3000  # rows used for silhouette and bootstrap stability
NULL_SAMPLE = 1500  # rows used for the "no structure" reference
N_BOOTSTRAP = 8
N_NULL = 3
K_MIN, K_MAX = 2, 10

# the rule's thresholds (recorded in every recommend_k output)
TOLERANCE = 0.02
STABILITY_THRESHOLD = 0.75
MIN_EXCESS = 0.05
MIN_SILHOUETTE = 0.15
MIN_CLUSTER_SHARE = 0.02
GIANT_CLUSTER_SHARE = 0.70

Algorithm = Literal["kmeans", "gmm"]
ALGORITHM_NAMES = {"kmeans": "k-means", "gmm": "Gaussian mixture", "hdbscan": "HDBSCAN"}


# ======================================================================================================
# preprocessing
# ======================================================================================================
class SkewLog(BaseEstimator, TransformerMixin):
    """``log1p`` for strongly right-skewed non-negative columns (decided at fit time), so a few very large
    values do not become clusters of their own."""

    def __init__(self, threshold: float = SKEW_LOG_THRESHOLD) -> None:
        self.threshold = threshold

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        flags = []
        for j in range(A.shape[1]):
            x = A[:, j][np.isfinite(A[:, j])]
            ok = False
            if x.size > 20 and x.min() >= 0 and x.std() > 0:
                skew = float(np.mean(((x - x.mean()) / x.std()) ** 3))
                ok = skew > self.threshold
            flags.append(ok)
        self.log_ = np.asarray(flags, dtype=bool)
        self.n_features_in_ = A.shape[1]
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{j}" for j in range(A.shape[1])]), object
        )
        return self

    def transform(self, X):
        A = np.array(X, dtype=float)
        if self.log_.any():
            A[:, self.log_] = np.log1p(np.clip(A[:, self.log_], 0.0, None))
        return A

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, object)


class Weight(BaseEstimator, TransformerMixin):
    """Multiply one-hot columns by a constant so categories do not outweigh numbers."""

    def __init__(self, weight: float = CATEGORY_WEIGHT) -> None:
        self.weight = weight

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * self.weight

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, object)


@dataclass
class Prepared:
    pipe: Pipeline  # fitted
    Z: np.ndarray
    numeric: list[str]
    categorical: list[str]
    skipped: list[tuple[str, str]]
    log_columns: list[str]
    blocks: list[list[int]]  # encoded column indices per input column (for the shuffled null)
    types: dict[str, str]

    @property
    def inputs(self) -> list[str]:
        return [*self.numeric, *self.categorical]


def _excluded(ctx: ToolContext, extra: list[str]) -> list[str]:
    """Columns to leave out: what the caller asked for plus everything the RUN excluded (policy included), so
    no caller can cluster on a column the policy removed."""
    run = ctx.state.excluded_columns() if ctx.state is not None else []
    return list(dict.fromkeys([*run, *extra]))


def select_columns(
    ctx: ToolContext, excluded: list[str]
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    numeric, categorical, skipped = [], [], []
    for c in ctx.columns:
        if c.name in excluded:
            skipped.append((c.name, "excluded by a decision of this run"))
        elif c.n_unique < 2:
            skipped.append((c.name, "constant: a single value"))
        elif c.semantic_type in ("numeric", "boolean"):
            numeric.append(c.name)
        elif c.semantic_type == "categorical":
            categorical.append(c.name)
        elif c.semantic_type == "id_like":
            skipped.append((c.name, "identifier-like: every row differs"))
        elif c.semantic_type == "datetime":
            skipped.append((c.name, "date: not used for similarity"))
        else:
            skipped.append((c.name, f"{c.semantic_type}: not used for similarity"))
    return numeric, categorical, skipped


# what build_preprocessor does, in words the agents are given so they do not describe steps that never happen
PREPROCESSING_TEXT = (
    "The clustering step fills missing numbers with the median, log-transforms strongly skewed non-negative "
    "numbers, standardizes numbers and one-hot encodes categories. It does not winsorize, clip, cap or trim "
    "values or remove outliers."
)


def build_preprocessor(
    numeric: list[str], categorical: list[str], max_categories: int = MAX_CATEGORIES
) -> Pipeline:
    parts: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        parts.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("log", SkewLog()),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        parts.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                max_categories=max_categories,
                                sparse_output=False,
                            ),
                        ),
                        ("weight", Weight()),
                    ]
                ),
                categorical,
            )
        )
    if not parts:
        raise ValueError(
            "No column is left to cluster on (all are identifiers, constants, dates, text or excluded)."
        )
    return Pipeline(
        [("columns", ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False))]
    )


def prepare_matrix(
    ctx: ToolContext, exclude: list[str] | None = None, max_categories: int = MAX_CATEGORIES
) -> Prepared:
    """Fit the preprocessing on the run's data (cached per column selection)."""
    ctx.require_train("clustering")
    excluded = _excluded(ctx, exclude or [])
    if ctx.target:
        excluded.append(ctx.target)
    key = (tuple(sorted(excluded)), max_categories)
    cache: dict = ctx.cache.setdefault("__cluster_prep__", {})
    if key in cache:
        return cache[key]
    numeric, categorical, skipped = select_columns(ctx, excluded)
    pipe = build_preprocessor(numeric, categorical, max_categories)
    types = {c.name: c.semantic_type for c in ctx.columns}
    X = to_model_frame(ctx.df, [*numeric, *categorical], types)
    Z = np.asarray(pipe.fit_transform(X), dtype=float)
    ct = pipe.named_steps["columns"]
    blocks: list[list[int]] = [[j] for j in range(len(numeric))]
    log_columns: list[str] = []
    if numeric:
        flags = ct.named_transformers_["num"].named_steps["log"].log_
        log_columns = [c for c, f in zip(numeric, flags, strict=True) if f]
    if categorical:
        enc = ct.named_transformers_["cat"].named_steps["onehot"]
        names = [str(n) for n in enc.get_feature_names_out()]
        start = len(numeric)
        for c in categorical:
            idx = [start + i for i, n in enumerate(names) if n.startswith(c + "_")]
            blocks.append(idx)
    prep = Prepared(pipe, Z, numeric, categorical, skipped, log_columns, [b for b in blocks if b], types)
    cache[key] = prep
    return prep


class SkippedColumn(Row):
    column: str
    reason: str


class ClusterPreprocessInput(ToolInput):
    exclude: list[str] = Field(default_factory=list, description="Extra columns to leave out.")
    max_categories: int = Field(MAX_CATEGORIES, ge=2, le=50)


class ClusterPreprocessOutput(ToolOutput):
    n_rows: int
    input_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    log_columns: list[str]
    skipped: list[SkippedColumn]
    n_features_out: int
    feature_names: list[str]
    scaled: bool
    category_weight: float
    n_missing_imputed: int


@tool()
def cluster_preprocess(ctx: ToolContext, inp: ClusterPreprocessInput) -> ClusterPreprocessOutput:
    """Prepare the data for clustering: median-impute and standardize numbers, one-hot and down-weight
    categories, and leave out identifiers, constants, dates, free text and every column the run excluded."""
    prep = prepare_matrix(ctx, inp.exclude, inp.max_categories)
    missing = int(sum(ctx.df[c].null_count() for c in prep.numeric))
    names = feature_names(prep.pipe)
    return ClusterPreprocessOutput(
        summary=f"Clustering uses {len(prep.inputs)} columns ({len(prep.numeric)} numeric, "
        f"{len(prep.categorical)} categorical), scaled to {prep.Z.shape[1]} features over "
        f"{prep.Z.shape[0]} rows; "
        f"{len(prep.skipped)} column(s) left out.",
        n_rows=int(prep.Z.shape[0]),
        input_columns=prep.inputs,
        numeric_columns=prep.numeric,
        categorical_columns=prep.categorical,
        log_columns=prep.log_columns,
        skipped=[SkippedColumn(column=c, reason=r) for c, r in prep.skipped],
        n_features_out=int(prep.Z.shape[1]),
        feature_names=names[:200],
        scaled=True,
        category_weight=CATEGORY_WEIGHT,
        n_missing_imputed=missing,
    )


# ======================================================================================================
# fitting
# ======================================================================================================
def _by_size(labels: np.ndarray, k: int) -> np.ndarray:
    """Cluster order: largest first (segment 1 is the biggest); ties keep the original order."""
    counts = np.bincount(labels, minlength=k)
    return np.argsort(-counts, kind="stable")


def fit_model(Z: np.ndarray, algorithm: Algorithm, k: int, seed: int, n_init: int = 10):
    """A fitted ``KMeans`` / ``GaussianMixture`` whose cluster numbers are ordered by size, and its labels."""
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
        order = _by_size(model.labels_, k)
        model.cluster_centers_ = model.cluster_centers_[order]
        labels = model.predict(Z)
        model.labels_ = labels.astype(model.labels_.dtype)
        return model, labels
    cov = "full" if Z.shape[1] <= 15 else "diag"
    model = GaussianMixture(
        n_components=k, covariance_type=cov, n_init=max(1, n_init // 5), reg_covar=1e-4, random_state=seed
    ).fit(Z)
    order = _by_size(model.predict(Z), k)
    for name in ("weights_", "means_", "covariances_", "precisions_", "precisions_cholesky_"):
        setattr(model, name, getattr(model, name)[order])
    return model, model.predict(Z)


def _silhouette(Z: np.ndarray, labels: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2:
        return None
    return float(silhouette_score(Z, labels))


def _sample(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))


def stability_score(
    Z: np.ndarray, algorithm: Algorithm, k: int, seed: int, n_boot: int = N_BOOTSTRAP
) -> float:
    """Mean adjusted Rand index between the clustering of ``Z`` and clusterings refit on bootstrap
    resamples of
    it (1 = the same groups every time)."""
    ref_model, ref = fit_model(Z, algorithm, k, seed, n_init=5)
    rng = np.random.default_rng(seed + k)
    scores = []
    for b in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        model, _ = fit_model(Z[idx], algorithm, k, seed + b + 1, n_init=3)
        scores.append(adjusted_rand_score(ref, model.predict(Z)))
    return float(np.mean(scores))


def null_references(
    Z: np.ndarray, blocks: list[list[int]], seed: int, n: int = N_NULL
) -> list[list[np.ndarray]]:
    """Two families of structure-free copies of ``Z``: columns shuffled independently, and one
    Gaussian blob."""
    rng = np.random.default_rng(seed + 7919)
    shuffled, gauss = [], []
    mean, cov = Z.mean(axis=0), np.atleast_2d(np.cov(Z, rowvar=False))
    for _ in range(n):
        S = Z.copy()
        for b in blocks:  # all encoded columns of one input column move together
            S[:, b] = Z[rng.permutation(len(Z))][:, b]
        shuffled.append(S)
        gauss.append(rng.multivariate_normal(mean, cov, size=len(Z), method="eigh"))
    return [shuffled, gauss]


def null_silhouette(references: list[list[np.ndarray]], algorithm: Algorithm, k: int, seed: int) -> float:
    means = []
    for family in references:
        values = []
        for S in family:
            _, labels = fit_model(S, algorithm, k, seed, n_init=3)
            values.append(_silhouette(S, labels) or 0.0)
        means.append(float(np.mean(values)))
    return max(means)


def _elbow(ks: list[int], inertia: list[float]) -> int:
    """The k farthest below the straight line from the first to the last point of the inertia curve."""
    if len(ks) < 3:
        return ks[0]
    x = (np.asarray(ks, float) - ks[0]) / (ks[-1] - ks[0])
    span = inertia[0] - inertia[-1]
    y = (np.asarray(inertia, float) - inertia[-1]) / (span if span else 1.0)
    return int(ks[int(np.argmax((1 - x) - y))])


class KRow(Row):
    k: int
    inertia: float
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    stability: float
    null_silhouette: float
    excess: float
    min_share: float
    max_share: float
    gmm_bic: float
    gmm_silhouette: float
    gmm_stability: float
    gmm_null_silhouette: float
    gmm_excess: float
    gmm_min_share: float
    gmm_max_share: float


class ChooseKInput(ToolInput):
    exclude: list[str] = Field(default_factory=list)
    k_min: int = Field(K_MIN, ge=2, le=20)
    k_max: int = Field(K_MAX, ge=2, le=20)
    seed: int | None = Field(None, description="Default: the run seed.")


class ChooseKOutput(ToolOutput):
    rows: list[KRow]
    n_rows: int
    n_evaluation_rows: int
    n_bootstrap: int
    elbow_k: int
    best_silhouette_k: int
    best_bic_k: int


@tool()
def choose_k(ctx: ToolContext, inp: ChooseKInput) -> ChooseKOutput:
    """Score k = 2..10: silhouette, Davies-Bouldin, Calinski-Harabasz, inertia (elbow), GMM BIC, bootstrap
    stability (adjusted Rand index) and the silhouette of structure-free reference data, for
    k-means and GMM."""
    seed = ctx.seed if inp.seed is None else inp.seed
    prep = prepare_matrix(ctx, inp.exclude)
    Z = prep.Z
    k_max = min(inp.k_max, len(np.unique(Z, axis=0)) - 1, len(Z) // 5)
    if k_max < inp.k_min:
        raise ValueError("Too few distinct rows to compare cluster counts.")
    ev = _sample(len(Z), EVAL_SAMPLE, seed)
    Ze = Z[ev]
    null_idx = _sample(len(Z), NULL_SAMPLE, seed + 1)
    refs = null_references(Z[null_idx], prep.blocks, seed)
    rows: list[KRow] = []
    for k in range(inp.k_min, k_max + 1):
        values: dict[str, Any] = {"k": k}
        for algo, prefix in (("kmeans", ""), ("gmm", "gmm_")):
            model, labels = fit_model(Z, algo, k, seed)  # type: ignore[arg-type]
            sil = _silhouette(Ze, labels[ev]) or 0.0
            # the observed value on the SAME sample size as the null, so the two are comparable
            on_null, _ = fit_model(Z[null_idx], algo, k, seed, n_init=3)  # type: ignore[arg-type]
            observed = _silhouette(Z[null_idx], on_null.predict(Z[null_idx])) or 0.0
            null = null_silhouette(refs, algo, k, seed)  # type: ignore[arg-type]
            shares = np.bincount(labels, minlength=k) / len(labels)
            values |= {
                f"{prefix}silhouette": round(sil, 5),
                f"{prefix}stability": round(stability_score(Ze, algo, k, seed), 5),  # type: ignore[arg-type]
                f"{prefix}null_silhouette": round(null, 5),
                f"{prefix}excess": round(observed - null, 5),
                f"{prefix}min_share": round(float(shares.min()), 5),
                f"{prefix}max_share": round(float(shares.max()), 5),
            }
            if algo == "kmeans":
                ok = len(np.unique(labels[ev])) > 1
                values |= {
                    "inertia": round(float(model.inertia_), 4),
                    "davies_bouldin": round(float(davies_bouldin_score(Ze, labels[ev])), 5) if ok else 0.0,
                    "calinski_harabasz": round(float(calinski_harabasz_score(Ze, labels[ev])), 3)
                    if ok
                    else 0.0,
                }
            else:
                values["gmm_bic"] = round(float(model.bic(Z)), 3)
        rows.append(KRow(**values))
    ks = [r.k for r in rows]
    elbow = _elbow(ks, [r.inertia for r in rows])
    best_sil = max(rows, key=lambda r: r.silhouette).k
    best_bic = min(rows, key=lambda r: r.gmm_bic).k
    out = ChooseKOutput(
        summary=f"Compared k from {ks[0]} to {ks[-1]} on {len(Z)} rows: highest silhouette at k = "
        f"{best_sil}, "
        f"inertia elbow at k = {elbow}, lowest GMM BIC at k = {best_bic}.",
        rows=rows,
        n_rows=len(Z),
        n_evaluation_rows=len(ev),
        n_bootstrap=N_BOOTSTRAP,
        elbow_k=elbow,
        best_silhouette_k=best_sil,
        best_bic_k=best_bic,
    )
    _keep(ctx, out)
    return out


# ======================================================================================================
# the rule
# ======================================================================================================
def _stats(row: dict[str, Any], algorithm: Algorithm) -> dict[str, float]:
    p = "" if algorithm == "kmeans" else "gmm_"
    keys = ("silhouette", "stability", "null_silhouette", "excess", "min_share", "max_share")
    return {"k": row["k"], **{k: float(row[p + k]) for k in keys}}


def apply_k_rule(
    rows: list[dict[str, Any]],
    algorithm: Algorithm,
    *,
    tolerance: float = TOLERANCE,
    stability_threshold: float = STABILITY_THRESHOLD,
    min_excess: float = MIN_EXCESS,
    min_silhouette: float = MIN_SILHOUETTE,
    min_share: float = MIN_CLUSTER_SHARE,
) -> tuple[dict[str, float] | None, list[int], float | None]:
    """``(chosen row stats or None, eligible k, best eligible silhouette)``. Pure; the Critic
    re-applies it."""
    stats = [_stats(r, algorithm) for r in rows]
    eligible = [
        s
        for s in stats
        if s["stability"] >= stability_threshold
        and s["excess"] >= min_excess
        and s["silhouette"] >= min_silhouette
        and s["min_share"] >= min_share
    ]
    if not eligible:
        return None, [], None
    best = max(s["silhouette"] for s in eligible)
    chosen = min((s for s in eligible if s["silhouette"] >= best - tolerance), key=lambda s: s["k"])
    return chosen, [int(s["k"]) for s in eligible], best


def pick_clustering(
    rows: list[dict[str, Any]], **thresholds: Any
) -> tuple[Algorithm | None, dict[str, float] | None, dict]:
    """The rule for both algorithms; k-means (simpler) wins unless the mixture is clearly better separated."""
    tolerance = thresholds.get("tolerance", TOLERANCE)
    km = apply_k_rule(rows, "kmeans", **thresholds)
    gm = apply_k_rule(rows, "gmm", **thresholds)
    detail = {"kmeans": km, "gmm": gm}
    a, b = km[0], gm[0]
    if a is None and b is None:
        return None, None, detail
    if a is None:
        return "gmm", b, detail
    if b is not None and b["silhouette"] > a["silhouette"] + tolerance:
        return "gmm", b, detail
    return "kmeans", a, detail


def load_cluster_output(ctx: ToolContext, ref: str, kind: str) -> dict[str, Any]:
    """The output of an earlier clustering tool of this session / run."""
    if not ref.startswith(kind + "-"):
        raise ValueError(f"{ref!r} is not a {kind} output id.")
    held = ctx.cache.get("__cluster_outputs__", {}).get(ref)
    if held is not None:
        return held
    if ctx.paths is not None:
        try:
            return load_output(ctx.paths, ref)["output"]
        except FileNotFoundError:
            pass
    raise KeyError(f"No output {ref!r} in this run.")


def _keep(ctx: ToolContext, out: ToolOutput) -> None:
    ctx.cache.setdefault("__cluster_outputs__", {})[ctx.current_output_id] = out.model_dump(mode="json")


class RecommendKInput(ToolInput):
    choose_k_ref: str = Field(description="Output id of choose_k.")
    tolerance: float = Field(TOLERANCE, ge=0, le=0.2)
    stability_threshold: float = Field(STABILITY_THRESHOLD, ge=0, le=1)
    min_excess: float = Field(MIN_EXCESS, ge=0, le=1)
    min_silhouette: float = Field(MIN_SILHOUETTE, ge=0, le=1)


class RecommendKOutput(ToolOutput):
    meaningful: bool
    verdict: str  # "clusters found" | "no meaningful clusters"
    k: int | None
    algorithm: str | None
    algorithm_name: str | None
    silhouette: float | None
    stability: float | None
    null_silhouette: float | None
    excess: float | None
    eligible_k: list[int]
    best_silhouette_any: float
    best_stability_any: float
    best_excess_any: float
    elbow_k: int
    tolerance: float
    stability_threshold: float
    min_excess: float
    min_silhouette: float
    reason: str


@tool()
def recommend_k(ctx: ToolContext, inp: RecommendKInput) -> RecommendKOutput:
    """Pick the number of clusters by rule: the smallest k within tolerance of the best silhouette among the k
    that are stable and clearly better than structure-free data; or report that there are no meaningful
    clusters. The reason is in plain English."""
    scores = load_cluster_output(ctx, inp.choose_k_ref, "choose_k")
    rows = scores["rows"]
    th = dict(
        tolerance=inp.tolerance,
        stability_threshold=inp.stability_threshold,
        min_excess=inp.min_excess,
        min_silhouette=inp.min_silhouette,
    )
    algo, chosen, detail = pick_clustering(rows, **th)
    best_sil = max(r["silhouette"] for r in rows)
    best_stab = max(r["stability"] for r in rows)
    best_exc = max(r["excess"] for r in rows)
    common = dict(
        best_silhouette_any=best_sil,
        best_stability_any=best_stab,
        best_excess_any=best_exc,
        elbow_k=scores["elbow_k"],
        **th,
    )
    if chosen is None or algo is None:
        why = []
        if best_exc < inp.min_excess:
            why.append(
                "no number of clusters separates the rows clearly better than the same data with "
                "its structure "
                f"destroyed (best margin {best_exc:.3f}, needed {inp.min_excess:.2f})"
            )
        if best_stab < inp.stability_threshold:
            why.append(
                f"the groups change when the data is resampled (best stability {best_stab:.2f}, needed "
                f"{inp.stability_threshold:.2f})"
            )
        if best_sil < inp.min_silhouette:
            why.append(f"the groups overlap almost completely (best silhouette {best_sil:.2f})")
        if not why:
            why.append("no number of clusters is at once stable, well separated and free of tiny groups")
        reason = "No meaningful clusters: " + "; ".join(why) + ". Treat the rows as one group."
        out = RecommendKOutput(
            summary=reason, meaningful=False, verdict="no meaningful clusters", k=None, algorithm=None,
            algorithm_name=None, silhouette=None, stability=None, null_silhouette=None, excess=None,
            eligible_k=[], reason=reason, **common,
        )  # fmt: skip
        _keep(ctx, out)
        return out
    k = int(chosen["k"])
    eligible, best = detail[algo][1], detail[algo][2]
    simpler = (
        ""
        if chosen["silhouette"] >= best
        else (
            f" It is the smallest k within {inp.tolerance:.2f} of the best eligible silhouette ({best:.2f})."
        )
    )
    reason = (
        f"{k} clusters ({ALGORITHM_NAMES[algo]}): silhouette {chosen['silhouette']:.2f} against "
        f"{chosen['null_silhouette']:.2f} for structure-free data, and stability {chosen['stability']:.2f} "
        f"when the data is resampled.{simpler}"
    )
    out = RecommendKOutput(
        summary=reason, meaningful=True, verdict="clusters found", k=k, algorithm=algo,
        algorithm_name=ALGORITHM_NAMES[algo], silhouette=chosen["silhouette"], stability=chosen["stability"],
        null_silhouette=chosen["null_silhouette"], excess=chosen["excess"], eligible_k=eligible,
        reason=reason,
        **common,
    )  # fmt: skip
    _keep(ctx, out)
    return out


# ======================================================================================================
# final clusterings
# ======================================================================================================
class ClusterSize(Row):
    cluster: int  # 1-based, largest first
    size: int
    share: float


class ClusterFitOutput(ToolOutput):
    algorithm: str
    k: int
    sizes: list[ClusterSize]
    largest_share: float
    silhouette: float | None
    davies_bouldin: float | None
    calinski_harabasz: float | None
    inertia: float | None = None
    bic: float | None = None
    noise_share: float | None = None
    agreement_ari: float | None = None  # with the labels of ``compare_ref``
    compare_ref: str | None = None


def _fit_output(
    ctx: ToolContext,
    algorithm: str,
    labels: np.ndarray,
    Z: np.ndarray,
    compare_ref: str | None = None,
    **extra: Any,
) -> ClusterFitOutput:
    """``labels``: 0-based cluster numbers; -1 = noise (HDBSCAN)."""
    n = len(labels)
    ids = sorted(int(i) for i in np.unique(labels) if i >= 0)
    sizes = [
        ClusterSize(cluster=i + 1, size=int((labels == i).sum()), share=float((labels == i).mean()))
        for i in ids
    ]
    idx = _sample(n, EVAL_SAMPLE, ctx.seed)
    idx = idx[labels[idx] >= 0]
    ok = len(ids) >= 2 and len(np.unique(labels[idx])) >= 2 and len(idx) > len(ids)
    held = ctx.cache.setdefault("__cluster_labels__", {})
    held[ctx.current_output_id] = labels
    ari = None
    if compare_ref:
        if compare_ref not in held:
            raise KeyError(f"No cluster labels for {compare_ref!r} in memory.")
        ari = float(adjusted_rand_score(held[compare_ref], labels))
    noise = float((labels < 0).mean()) if algorithm == "hdbscan" else None
    sil = _silhouette(Z[idx], labels[idx]) if ok else None
    text = f"{ALGORITHM_NAMES[algorithm]}: {len(ids)} cluster(s)"
    if sil is not None:
        text += f", silhouette {sil:.2f}"
    if noise is not None:
        text += f", {noise:.0%} of rows left as noise"
    if ari is not None:
        text += f", agreement with the chosen clustering (ARI) {ari:.2f}"
    out = ClusterFitOutput(
        summary=text + ".",
        algorithm=algorithm,
        k=len(ids),
        sizes=sizes,
        largest_share=max((s.share for s in sizes), default=0.0),
        silhouette=finite(sil),
        davies_bouldin=float(davies_bouldin_score(Z[idx], labels[idx])) if ok else None,
        calinski_harabasz=float(calinski_harabasz_score(Z[idx], labels[idx])) if ok else None,
        noise_share=noise,
        agreement_ari=ari,
        compare_ref=compare_ref,
        **extra,
    )
    _keep(ctx, out)
    return out


class ClusterKMeansInput(ToolInput):
    k: int = Field(ge=2, le=20)
    exclude: list[str] = Field(default_factory=list)
    compare_ref: str | None = None


@tool()
def cluster_kmeans(ctx: ToolContext, inp: ClusterKMeansInput) -> ClusterFitOutput:
    """k-means with ``k`` clusters on the prepared data (clusters numbered by size, largest first)."""
    prep = prepare_matrix(ctx, inp.exclude)
    model, labels = fit_model(prep.Z, "kmeans", inp.k, ctx.seed)
    return _fit_output(ctx, "kmeans", labels, prep.Z, inp.compare_ref, inertia=float(model.inertia_))


class ClusterGMMInput(ToolInput):
    k: int = Field(ge=2, le=20)
    exclude: list[str] = Field(default_factory=list)
    compare_ref: str | None = None


@tool()
def cluster_gmm(ctx: ToolContext, inp: ClusterGMMInput) -> ClusterFitOutput:
    """Gaussian mixture with ``k`` components on the prepared data (elliptical clusters, soft membership)."""
    prep = prepare_matrix(ctx, inp.exclude)
    model, labels = fit_model(prep.Z, "gmm", inp.k, ctx.seed)
    return _fit_output(ctx, "gmm", labels, prep.Z, inp.compare_ref, bic=float(model.bic(prep.Z)))


class ClusterHDBSCANInput(ToolInput):
    min_cluster_size: int | None = Field(None, ge=2, description="Default: 2 % of the rows, at least 10.")
    exclude: list[str] = Field(default_factory=list)
    compare_ref: str | None = None
    max_rows: int = Field(10_000, ge=100, le=30_000)


@tool()
def cluster_hdbscan(ctx: ToolContext, inp: ClusterHDBSCANInput) -> ClusterFitOutput:
    """Density-based clustering (sklearn HDBSCAN): finds its own number of clusters and leaves rows that fit
    none as noise. A cross-check only: it cannot assign new rows."""
    prep = prepare_matrix(ctx, inp.exclude)
    idx = _sample(len(prep.Z), inp.max_rows, ctx.seed)
    Z = prep.Z[idx]
    size = inp.min_cluster_size or max(10, int(0.02 * len(Z)))
    labels = HDBSCAN(
        min_cluster_size=size, min_samples=min(10, size), n_jobs=ctx.n_jobs, copy=True
    ).fit_predict(Z)
    ids = sorted((int(i) for i in np.unique(labels) if i >= 0), key=lambda i: -(labels == i).sum())
    ordered = np.full_like(labels, -1)
    for new, old in enumerate(ids):
        ordered[labels == old] = new
    compare = inp.compare_ref if len(idx) == len(prep.Z) else None
    return _fit_output(ctx, "hdbscan", ordered, Z, compare)


# ======================================================================================================
# profiles and 2D view
# ======================================================================================================
class NumericProfile(Row):
    column: str
    mean: float | None
    overall_mean: float | None
    difference: float | None  # cluster mean minus overall mean, in overall standard deviations


class CategoryShare(Row):
    column: str
    value: str
    share: float
    overall_share: float


class Distinguishing(Row):
    column: str
    kind: str  # numeric | category
    direction: str  # higher | lower | more | less
    value: str | None  # the category, for kind "category"
    cluster_value: float  # mean, or share of the category
    overall_value: float
    effect: float  # standardized difference; larger = more distinctive
    text: str  # e.g. "higher monthly_spend", "more plan = premium"


class ClusterProfile(Row):
    cluster: int
    size: int
    share: float
    distinguishing: list[Distinguishing]
    numeric: list[NumericProfile]
    categories: list[CategoryShare]
    headline: str  # the distinguishing features as one phrase
    key_shares: list[CategoryShare] = Field(
        default_factory=list
    )  # every category that distinguishes ANY cluster


class ClusterProfilesInput(ToolInput):
    labels_ref: str = Field(description="Output id of cluster_kmeans or cluster_gmm.")
    exclude: list[str] = Field(default_factory=list)
    top_features: int = Field(4, ge=1, le=8)


class ClusterProfilesOutput(ToolOutput):
    labels_ref: str
    n_rows: int
    k: int
    columns: list[str]
    clusters: list[ClusterProfile]


def _labels(ctx: ToolContext, ref: str, exclude: list[str]) -> np.ndarray:
    """Labels of an earlier fit, refit deterministically when they are no longer in memory."""
    held = ctx.cache.get("__cluster_labels__", {})
    if ref in held:
        return held[ref]
    algo = (
        "gmm" if ref.startswith("cluster_gmm-") else "kmeans" if ref.startswith("cluster_kmeans-") else None
    )
    if algo is None:
        raise KeyError(f"No cluster labels for {ref!r}: run cluster_kmeans or cluster_gmm first.")
    k = load_cluster_output(ctx, ref, f"cluster_{algo}")["k"]
    return fit_model(prepare_matrix(ctx, exclude).Z, algo, k, ctx.seed)[1]  # type: ignore[arg-type]


@tool()
def cluster_profiles(ctx: ToolContext, inp: ClusterProfilesInput) -> ClusterProfilesOutput:
    """Describe each cluster: size, numeric means against the overall means, most common categories and the
    features that set it apart most (standardized differences)."""
    prep = prepare_matrix(ctx, inp.exclude)
    labels = _labels(ctx, inp.labels_ref, inp.exclude)
    n = len(labels)
    frame = to_model_frame(ctx.df, prep.inputs, prep.types)
    clusters: list[ClusterProfile] = []
    ids = sorted(int(i) for i in np.unique(labels) if i >= 0)
    for i in ids:
        mask = labels == i
        numeric, cats, marks = [], [], []
        for c in prep.numeric:
            x = frame[c].to_numpy(dtype=float)
            overall, std = np.nanmean(x), np.nanstd(x)
            mean = np.nanmean(x[mask]) if np.isfinite(x[mask]).any() else np.nan
            diff = (mean - overall) / std if std > 0 and np.isfinite(mean) else 0.0
            numeric.append(
                NumericProfile(
                    column=c, mean=finite(mean), overall_mean=finite(overall), difference=finite(diff)
                )
            )
            if abs(diff) >= 0.2 and np.isfinite(mean):
                direction = "higher" if diff > 0 else "lower"
                marks.append(
                    Distinguishing(
                        column=c,
                        kind="numeric",
                        direction=direction,
                        value=None,
                        cluster_value=float(mean),
                        overall_value=float(overall),
                        effect=float(abs(diff)),
                        text=f"{direction} {c}",
                    )  # fmt: skip
                )
        for c in prep.categorical:
            col = frame[c].astype(object).where(frame[c].notna(), "(missing)").to_numpy()
            values, counts = np.unique(col[mask].astype(str), return_counts=True)
            order = np.argsort(-counts, kind="stable")
            every = col.astype(str)
            for j in order[:2]:
                share, overall = float(counts[j] / mask.sum()), float((every == values[j]).mean())
                cats.append(
                    CategoryShare(column=c, value=str(values[j])[:60], share=share, overall_share=overall)
                )
            if len(order):
                diffs = []
                for j in order[:6]:
                    share, overall = float(counts[j] / mask.sum()), float((every == values[j]).mean())
                    spread = np.sqrt(max(overall * (1 - overall), 1e-9))
                    diffs.append(((share - overall) / spread, str(values[j])[:60], share, overall))
                effect, value, share, overall = max(diffs, key=lambda d: abs(d[0]))
                if abs(effect) >= 0.2:
                    direction = "more" if effect > 0 else "less"
                    marks.append(
                        Distinguishing(
                            column=c,
                            kind="category",
                            direction=direction,
                            value=value,
                            cluster_value=share,
                            overall_value=overall,
                            effect=float(abs(effect)),
                            text=f"{direction} {c} = {value}",
                        )  # fmt: skip
                    )
        marks.sort(key=lambda m: -m.effect)
        top = marks[: inp.top_features]
        clusters.append(
            ClusterProfile(
                cluster=i + 1,
                size=int(mask.sum()),
                share=float(mask.sum() / n),
                distinguishing=top,
                numeric=numeric,
                categories=cats,
                headline=", ".join(m.text for m in top[:3]) or "close to the overall average",
            )  # fmt: skip
        )
    # so that clusters can be compared side by side, each also records its share of every
    # distinguishing category
    keys = sorted({(d.column, d.value) for c in clusters for d in c.distinguishing if d.value is not None})
    for column, value in keys:
        every = frame[column].astype(object).where(frame[column].notna(), "(missing)").to_numpy().astype(str)
        every = np.array([v[:60] for v in every])
        for c in clusters:
            mask = labels == c.cluster - 1
            c.key_shares.append(
                CategoryShare(
                    column=column,
                    value=value,
                    share=float((every[mask] == value).mean()),
                    overall_share=float((every == value).mean()),
                )  # fmt: skip
            )
    text = "; ".join(f"cluster {c.cluster} ({c.share:.0%}): {c.headline}" for c in clusters)
    out = ClusterProfilesOutput(
        summary=f"{len(clusters)} clusters. {text}."[:900],
        labels_ref=inp.labels_ref,
        n_rows=n,
        k=len(clusters),
        columns=prep.inputs,
        clusters=clusters,
    )
    _keep(ctx, out)
    return out


class Embedding2DInput(ToolInput):
    labels_ref: str | None = Field(None, description="Colour the points by these clusters.")
    method: Literal["pca", "umap"] = "pca"
    max_points: int = Field(1500, ge=100, le=5000)
    exclude: list[str] = Field(default_factory=list)


class Embedding2DOutput(ToolOutput):
    method: str
    n_points: int
    explained_variance: float | None  # share of the spread the two axes keep (PCA)
    x: list[float]
    y: list[float]
    cluster: list[int]  # 1-based; 0 = no cluster


@tool()
def embedding_2d(ctx: ToolContext, inp: Embedding2DInput) -> Embedding2DOutput:
    """Project the prepared data to two dimensions for plotting (PCA; UMAP only if it is already
    installed)."""
    prep = prepare_matrix(ctx, inp.exclude)
    labels = _labels(ctx, inp.labels_ref, inp.exclude) if inp.labels_ref else np.full(len(prep.Z), -1)
    method, explained = inp.method, None
    if method == "umap" and importlib.util.find_spec("umap") is None:
        method = "pca"
    idx = _sample(len(prep.Z), inp.max_points, ctx.seed)
    Z = prep.Z
    if Z.shape[1] == 1:
        Z = np.hstack([Z, np.zeros_like(Z)])
    if method == "umap":
        import umap

        points = umap.UMAP(n_components=2, random_state=ctx.seed).fit_transform(Z[idx])
    else:
        pca = PCA(n_components=2, random_state=ctx.seed).fit(Z)
        points, explained = pca.transform(Z[idx]), float(pca.explained_variance_ratio_.sum())
    note = f", keeping {explained:.0%} of the spread" if explained is not None else ""
    out = Embedding2DOutput(
        summary=f"2D {method.upper()} view of {len(idx)} rows{note}.",
        method=method,
        n_points=len(idx),
        explained_variance=explained,
        x=[round(float(v), 4) for v in points[:, 0]],
        y=[round(float(v), 4) for v in points[:, 1]],
        cluster=[int(v) + 1 for v in labels[idx]],
    )
    _keep(ctx, out)
    return out


# ======================================================================================================
# charts
# ======================================================================================================
class KChartInput(ToolInput):
    choose_k_ref: str
    recommend_ref: str


@tool()
def k_selection_chart(ctx: ToolContext, inp: KChartInput) -> ChartOutput:
    """How each number of clusters scores: silhouette (with the structure-free reference), stability and
    inertia, with the recommended k starred."""
    s = load_cluster_output(ctx, inp.choose_k_ref, "choose_k")
    r = load_cluster_output(ctx, inp.recommend_ref, "recommend_k")
    rows = s["rows"]
    ks = [x["k"] for x in rows]
    algo = r["algorithm"] or "kmeans"
    p = "" if algo == "kmeans" else "gmm_"
    titles = ("Separation (silhouette)", "Stability (resampling)", "Inertia (elbow)")
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)
    series = [
        (1, f"{p}silhouette", "this data", PRIMARY, "solid"),
        (1, f"{p}null_silhouette", "structure-free data", "#999999", "dash"),
        (2, f"{p}stability", "stability", CATEGORICAL[2], "solid"),
        (3, "inertia", "inertia (k-means)", CATEGORICAL[1], "solid"),
    ]
    for col, key, name, color, dash in series:
        fig.add_trace(
            go.Scatter(
                x=ks, y=[x[key] for x in rows], mode="lines+markers", name=name,
                line={"color": color, "dash": dash},
            ),
            row=1, col=col,
        )  # fmt: skip
    fig.add_hline(y=r["stability_threshold"], line={"color": "#999999", "dash": "dot"}, row=1, col=2)
    if r["k"] is not None:
        hit = next(x for x in rows if x["k"] == r["k"])
        for col, key in ((1, f"{p}silhouette"), (2, f"{p}stability"), (3, "inertia")):
            fig.add_trace(
                go.Scatter(
                    x=[r["k"]], y=[hit[key]], mode="markers", name="recommended k", showlegend=col == 1,
                    marker={"symbol": "star", "size": 17, "color": CATEGORICAL[5]},
                ),
                row=1, col=col,
            )  # fmt: skip
    title = f"Choosing the number of clusters ({ALGORITHM_NAMES[algo]})"
    if r["k"] is None:
        title += ": no meaningful clusters"
    _layout(fig, title)
    fig.update_layout(height=360, legend={"orientation": "h", "y": -0.18}, margin={"t": 80, "b": 70})
    fig.update_xaxes(title_text="clusters (k)", dtick=1)
    return ChartOutput(summary=f"{title}.", title=title, figure=fig_json(fig))


class ScatterInput(ToolInput):
    embedding_ref: str


@tool()
def cluster_scatter(ctx: ToolContext, inp: ScatterInput) -> ChartOutput:
    """The two-dimensional view of the rows, coloured by cluster."""
    e = load_cluster_output(ctx, inp.embedding_ref, "embedding_2d")
    x, y, lab = np.asarray(e["x"]), np.asarray(e["y"]), np.asarray(e["cluster"])
    fig = go.Figure()
    for i in sorted(np.unique(lab)):
        m = lab == i
        fig.add_trace(
            go.Scatter(
                x=x[m].tolist(),
                y=y[m].tolist(),
                mode="markers",
                name=f"Segment {i}" if i else "all rows",
                marker={
                    "size": 5,
                    "opacity": 0.65,
                    "color": CATEGORICAL[(i - 1) % len(CATEGORICAL)] if i else "#888888",
                },
            )  # fmt: skip
        )
    axis = "UMAP" if e["method"] == "umap" else "Principal component"
    title = "Rows in two dimensions, coloured by segment"
    _layout(fig, title, f"{axis} 1", f"{axis} 2")
    fig.update_layout(height=420, legend={"orientation": "h", "y": -0.2})
    return ChartOutput(summary=f"{title} ({e['n_points']} rows).", title=title, figure=fig_json(fig))


class HeatmapInput(ToolInput):
    profile_ref: str
    max_features: int = Field(14, ge=2, le=30)


@tool()
def profile_heatmap(ctx: ToolContext, inp: HeatmapInput) -> ChartOutput:
    """Heatmap of how each segment differs from the average row on the most distinctive features."""
    p = load_cluster_output(ctx, inp.profile_ref, "cluster_profiles")
    strength: dict[tuple[str, str | None], float] = {}
    for c in p["clusters"]:
        for d in c["distinguishing"]:
            key = (d["column"], d["value"])
            strength[key] = max(strength.get(key, 0.0), d["effect"])
    keys = sorted(strength, key=lambda k: -strength[k])[: inp.max_features]
    if not keys:
        keys = [(r["column"], None) for r in p["clusters"][0]["numeric"][: inp.max_features]]
    z, text = [], []
    for column, value in keys:
        line, words = [], []
        for c in p["clusters"]:
            if value is None:
                row = next((r for r in c["numeric"] if r["column"] == column), None)
                diff = (row or {}).get("difference") or 0.0
                words.append(f"mean {row['mean']:.4g}" if row and row["mean"] is not None else "")
            else:
                row = next(r for r in c["key_shares"] if r["column"] == column and r["value"] == value)
                share, overall = row["share"], row["overall_share"]
                diff = (share - overall) / max(np.sqrt(overall * (1 - overall)), 1e-9)
                words.append(f"{share:.0%}")
            line.append(round(float(diff), 3))
        z.append(line)
        text.append(words)
    labels = [c if v is None else f"{c} = {v}" for c, v in keys]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"Segment {c['cluster']}" for c in p["clusters"]],
            y=labels,
            text=text,
            texttemplate="%{text}",
            colorscale=DIVERGING,
            zmid=0,
            colorbar={"title": "vs average"},
        )  # fmt: skip
    )
    title = "What sets each segment apart"
    _layout(fig, title)
    fig.update_layout(height=max(300, 34 * len(labels) + 120), plot_bgcolor=NEUTRALS["white"])
    fig.update_yaxes(autorange="reversed")
    return ChartOutput(summary=f"{title}: {len(labels)} features.", title=title, figure=fig_json(fig))


def ground_truth_ari(ctx: ToolContext, labels_ref: str, truth: pl.Series) -> float:
    """Evaluation helper (benchmarks only, not a tool): adjusted Rand index of a clustering against planted
    labels held outside the dataset."""
    return float(adjusted_rand_score(truth.to_numpy(), _labels(ctx, labels_ref, [])))
