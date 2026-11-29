"""The "naive AutoML" baseline the agents are compared with.

Default LightGBM on ALL columns: no leakage handling, no identifier removal, no feature engineering, no tuning,
the same train/test split as the agent run. It shows what an unsupervised pipeline would report: on a leaky
dataset the cross-validated score looks wonderful (inflated), and our honest pipeline's score looks lower.

EVAL-ONLY. This reads the run's held-out ``test.parquet`` directly, AFTER the agent run has finished, to score a
baseline on the same rows. It is never called by the agent pipeline, so the "held-out split is read once, by the
final evaluation" rule applies to the pipeline, not to this post-hoc comparison. Never import it from agents/.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import KFold, StratifiedKFold

from dsagent.core.metrics import compute_metric, get_metric
from dsagent.core.state import TaskType
from dsagent.evals.agent_scoring import NaiveResult


def _to_frame(df: pl.DataFrame, target: str, cat_levels: dict[str, list[str]]) -> pd.DataFrame:
    """Features as pandas: datetimes -> epoch numbers, text/bool -> category, numbers unchanged."""
    cols: dict[str, pd.Series] = {}
    for name in df.columns:
        if name == target:
            continue
        s, dt = df[name], df[name].dtype
        if dt in (pl.Date, pl.Datetime):
            cols[name] = (s.dt.epoch("d") if dt == pl.Date else s.dt.epoch("s")).cast(pl.Float64).to_pandas()
        elif dt.is_numeric():
            cols[name] = s.cast(pl.Float64).to_pandas()
        else:
            cols[name] = pd.Categorical(s.cast(pl.String).to_pandas(), categories=cat_levels[name])
    return pd.DataFrame(cols)


def _levels(train: pl.DataFrame, test: pl.DataFrame, target: str) -> dict[str, list[str]]:
    out = {}
    for name in train.columns:
        dt = train[name].dtype
        if name == target or dt in (pl.Date, pl.Datetime) or dt.is_numeric():
            continue
        both = pl.concat([train[name].cast(pl.String), test[name].cast(pl.String)]).drop_nulls().unique()
        out[name] = sorted(both.to_list())
    return out


def _predict(model, X: pd.DataFrame, metric: str, task: TaskType, classes: list) -> float | np.ndarray:
    needs = get_metric(metric, task).needs
    if needs == "proba":
        p = model.predict_proba(X)
        return p[:, 1] if task == "binary" else p
    return model.predict(X)


def _score(metric: str, task: TaskType, y: np.ndarray, pred, classes: list) -> float:
    kw = {"labels": list(range(len(classes)))} if metric == "log_loss" and task == "multiclass" else {}
    return compute_metric(metric, y, pred, task, **kw)


def naive_baseline(
    train_path: str | Path,
    test_path: str | Path,
    *,
    target: str,
    task_type: TaskType,
    metric: str,
    seed: int,
    folds: int = 5,
    n_jobs: int = 2,
) -> NaiveResult:
    """Default LightGBM (CV on train, then fit on train / score on the held-out test) on every column."""
    from lightgbm import LGBMClassifier, LGBMRegressor

    t0 = time.perf_counter()
    train, test = pl.read_parquet(train_path), pl.read_parquet(test_path)
    levels = _levels(train, test, target)
    Xtr, Xte = _to_frame(train, target, levels), _to_frame(test, target, levels)
    classification = task_type != "regression"
    if classification:
        classes = sorted(train[target].drop_nulls().unique().cast(pl.String).to_list())
        idx = {c: i for i, c in enumerate(classes)}
        ytr = np.array([idx[v] for v in train[target].cast(pl.String).to_list()])
        keep = np.array([v in idx for v in test[target].cast(pl.String).to_list()])
        yte = np.array([idx.get(v, -1) for v in test[target].cast(pl.String).to_list()])
        Xte, yte = Xte[keep].reset_index(drop=True), yte[keep]
    else:
        classes = []
        ytr, yte = train[target].cast(pl.Float64).to_numpy(), test[target].cast(pl.Float64).to_numpy()

    def make():
        kw = dict(n_jobs=n_jobs, random_state=seed, verbose=-1)
        return LGBMClassifier(**kw) if classification else LGBMRegressor(**kw)

    splitter = (
        StratifiedKFold(folds, shuffle=True, random_state=seed)
        if classification
        else KFold(folds, shuffle=True, random_state=seed)
    )
    scores = []
    for tr, va in splitter.split(Xtr, ytr):
        m = make().fit(Xtr.iloc[tr], ytr[tr])
        scores.append(
            _score(metric, task_type, ytr[va], _predict(m, Xtr.iloc[va], metric, task_type, classes), classes)
        )
    model = make().fit(Xtr, ytr)
    test_score = _score(metric, task_type, yte, _predict(model, Xte, metric, task_type, classes), classes)
    return NaiveResult(
        metric=metric,
        higher_is_better=get_metric(metric, task_type).higher_is_better,
        cv_mean=float(np.mean(scores)),
        cv_std=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        test_score=float(test_score),
        n_features=Xtr.shape[1],
        seconds=round(time.perf_counter() - t0, 2),
    )
