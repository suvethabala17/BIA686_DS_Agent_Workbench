"""Metric registry per task type, each with its "higher is better" direction.

Deterministic wrappers around scikit-learn metrics. Agents pick a metric *name* from
``list_metrics_for_task``; numbers only ever come from ``compute_metric``.

- binary:      roc_auc, pr_auc, f1, log_loss, accuracy
- multiclass:  macro_f1, log_loss, accuracy
- regression:  rmse, mae, r2

``needs`` says what the metric consumes: ``"label"`` (hard predictions), ``"proba"`` (class
probabilities; for binary a 1-D array of P(positive) or an (n, 2) array), ``"value"`` (regression).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from sklearn import metrics as skm

from dsagent.core.state import TaskType


def _pos_proba(p: Any) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p[:, 1] if p.ndim == 2 else p


def _roc_auc(y, p, **_):
    return skm.roc_auc_score(y, _pos_proba(p))


def _pr_auc(y, p, **_):
    return skm.average_precision_score(y, _pos_proba(p))


def _f1(y, yhat, **_):
    return skm.f1_score(y, yhat)


def _log_loss(y, p, labels=None, **_):
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([1 - p, p])
    return skm.log_loss(y, p, labels=labels)


def _accuracy(y, yhat, **_):
    return skm.accuracy_score(y, yhat)


def _macro_f1(y, yhat, **_):
    return skm.f1_score(y, yhat, average="macro")


def _rmse(y, yhat, **_):
    return float(np.sqrt(skm.mean_squared_error(y, yhat)))


def _mae(y, yhat, **_):
    return skm.mean_absolute_error(y, yhat)


def _r2(y, yhat, **_):
    return skm.r2_score(y, yhat)


@dataclass(frozen=True)
class Metric:
    name: str
    task_types: tuple[TaskType, ...]
    higher_is_better: bool
    needs: Literal["label", "proba", "value"]
    sklearn_scoring: str  # name usable as sklearn's ``scoring=`` (sign-flipped for losses)
    description: str
    fn: Callable[..., float]


class MetricInfo(BaseModel):
    """Serializable view of a metric (what the principal agent sees)."""

    name: str
    task_type: TaskType
    higher_is_better: bool
    needs: str
    description: str


METRICS: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric("roc_auc", ("binary",), True, "proba", "roc_auc", "Area under the ROC curve", _roc_auc),
        Metric(
            "pr_auc",
            ("binary",),
            True,
            "proba",
            "average_precision",
            "Average precision (area under the precision-recall curve); good for rare positives",
            _pr_auc,
        ),
        Metric("f1", ("binary",), True, "label", "f1", "F1 of the positive class", _f1),
        Metric(
            "log_loss",
            ("binary", "multiclass"),
            False,
            "proba",
            "neg_log_loss",
            "Cross-entropy of predicted probabilities",
            _log_loss,
        ),
        Metric(
            "accuracy",
            ("binary", "multiclass"),
            True,
            "label",
            "accuracy",
            "Share of correct labels",
            _accuracy,
        ),
        Metric(
            "macro_f1",
            ("multiclass",),
            True,
            "label",
            "f1_macro",
            "Unweighted mean of per-class F1",
            _macro_f1,
        ),
        Metric(
            "rmse",
            ("regression",),
            False,
            "value",
            "neg_root_mean_squared_error",
            "Root mean squared error (same units as the target)",
            _rmse,
        ),
        Metric(
            "mae",
            ("regression",),
            False,
            "value",
            "neg_mean_absolute_error",
            "Mean absolute error (same units as the target)",
            _mae,
        ),
        Metric("r2", ("regression",), True, "value", "r2", "Coefficient of determination", _r2),
    ]
}

DEFAULT_METRIC: dict[str, str] = {"binary": "roc_auc", "multiclass": "macro_f1", "regression": "rmse"}


def list_metrics_for_task(task_type: TaskType) -> list[MetricInfo]:
    """Metrics valid for ``task_type`` (used by the principal agent to validate a user's metric)."""
    return [
        MetricInfo(
            name=m.name,
            task_type=task_type,
            higher_is_better=m.higher_is_better,
            needs=m.needs,
            description=m.description,
        )
        for m in METRICS.values()
        if task_type in m.task_types
    ]


def get_metric(name: str, task_type: TaskType | None = None) -> Metric:
    """Look up a metric; raises ``KeyError`` if unknown or not valid for ``task_type``."""
    if name not in METRICS:
        raise KeyError(f"Unknown metric {name!r}. Known: {sorted(METRICS)}")
    m = METRICS[name]
    if task_type is not None and task_type not in m.task_types:
        raise KeyError(f"Metric {name!r} is not valid for task type {task_type!r}")
    return m


def higher_is_better(name: str) -> bool:
    return get_metric(name).higher_is_better


def compute_metric(
    name: str, y_true: Any, y_pred: Any, task_type: TaskType | None = None, **kw: Any
) -> float:
    """Compute metric ``name``.

    ``y_pred`` is labels, probabilities, or values according to ``Metric.needs``.
    """
    return float(get_metric(name, task_type).fn(y_true, y_pred, **kw))
