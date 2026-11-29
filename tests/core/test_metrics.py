from __future__ import annotations

import numpy as np
import pytest

from dsagent.core.metrics import (
    DEFAULT_METRIC,
    METRICS,
    compute_metric,
    get_metric,
    higher_is_better,
    list_metrics_for_task,
)


def _names(task):
    return {m.name for m in list_metrics_for_task(task)}


def test_registry_matches_spec_per_task_type():
    assert _names("binary") == {"roc_auc", "pr_auc", "f1", "log_loss", "accuracy"}
    assert _names("multiclass") == {"macro_f1", "log_loss", "accuracy"}
    assert _names("regression") == {"rmse", "mae", "r2"}


def test_directions():
    higher = {"roc_auc", "pr_auc", "f1", "accuracy", "macro_f1", "r2"}
    lower = {"log_loss", "rmse", "mae"}
    assert {n for n in METRICS if higher_is_better(n)} == higher
    assert {n for n in METRICS if not higher_is_better(n)} == lower


def test_defaults_are_valid_for_their_task():
    for task, name in DEFAULT_METRIC.items():
        assert get_metric(name, task).name == name


def test_invalid_metric_or_task_raises():
    with pytest.raises(KeyError, match="Unknown"):
        get_metric("auc_roc")
    with pytest.raises(KeyError, match="not valid"):
        get_metric("rmse", "binary")
    with pytest.raises(KeyError):
        compute_metric("macro_f1", [0, 1], [0, 1], "binary")


def test_known_values_binary():
    y = np.array([0, 0, 1, 1])
    assert compute_metric("roc_auc", y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_metric("roc_auc", y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert compute_metric("pr_auc", y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_metric("accuracy", y, [0, 1, 1, 1]) == 0.75
    assert compute_metric("f1", y, [0, 0, 1, 0]) == pytest.approx(2 / 3)
    p = np.array([0.1, 0.2, 0.8, 0.9])
    expect = -np.mean(np.log([0.9, 0.8, 0.8, 0.9]))
    assert compute_metric("log_loss", y, p) == pytest.approx(expect)
    assert compute_metric("log_loss", y, np.column_stack([1 - p, p])) == pytest.approx(
        expect
    )  # (n, 2) proba too


def test_known_values_multiclass_and_regression():
    y = [0, 1, 2, 2]
    assert compute_metric("macro_f1", y, y, "multiclass") == 1.0
    proba = np.eye(3)[y] * 0.85 + 0.05  # rows sum to 1: 0.9 on the true class, 0.05 elsewhere
    assert compute_metric("log_loss", y, proba, "multiclass", labels=[0, 1, 2]) == pytest.approx(-np.log(0.9))
    assert compute_metric("rmse", [0, 0], [3, 4], "regression") == pytest.approx(np.sqrt(12.5))
    assert compute_metric("mae", [0, 0], [3, 4], "regression") == 3.5
    assert compute_metric("r2", [1, 2, 3], [1, 2, 3], "regression") == 1.0


def test_sklearn_scoring_names_are_valid():
    from sklearn.metrics import get_scorer_names

    valid = set(get_scorer_names())
    assert all(m.sklearn_scoring in valid for m in METRICS.values())


def test_metric_info_is_serializable():
    info = list_metrics_for_task("binary")[0]
    assert info.model_dump_json() and info.task_type == "binary"
