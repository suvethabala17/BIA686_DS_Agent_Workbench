from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ScopeError, ToolContext
from dsagent.core.loading import read_table
from dsagent.tools import profiling as P


def _ctx(bench_dir, name, target, scope="train", **kw):
    df = read_table(bench_dir / f"{name}.csv")
    return ToolContext.from_frame(df, target=target, scope=scope, **kw)


# ---- profile_dataset --------------------------------------------------------------------------------
def test_profile_dataset_counts_and_summary():
    df = pl.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, None] * 25,
            "b": ["x", "y", "x", "x"] * 25,
            "c": [True, False] * 50,
            "d": [None] * 100,
        }
    )
    ctx = ToolContext.from_frame(df, scope="pre_split")
    out = P.profile_dataset(ctx, P.ProfileDatasetInput(top_k=2))
    assert out.n_rows == 100 and out.n_cols == 4
    by = {c.name: c for c in out.columns}
    assert by["a"].n_missing == 25 and by["a"].pct_missing == 0.25
    assert (
        by["a"].numeric.min == 1.0
        and by["a"].numeric.max == 3.0
        and by["a"].numeric.mean == pytest.approx(2.0)
    )
    assert by["b"].top_values[0].value == "x" and by["b"].top_values[0].count == 75
    assert len(by["b"].top_values) == 2
    assert out.columns_with_missing[0] == "d"
    assert "100 rows x 4 cols" in out.summary and len(out.summary) < 400
    assert out.output_id == "profile_dataset-001"


def test_profile_dataset_column_subset_and_unknown_column():
    ctx = ToolContext.from_frame(pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), scope="pre_split")
    assert [c.name for c in P.profile_dataset(ctx, P.ProfileDatasetInput(columns=["b"])).columns] == ["b"]
    with pytest.raises(ValueError, match="Unknown columns"):
        P.profile_dataset(ctx, P.ProfileDatasetInput(columns=["zzz"]))


def test_profile_datetime_range(bench_dir):
    ctx = _ctx(bench_dir, "clean_housing", "price")
    out = P.profile_dataset(ctx, P.ProfileDatasetInput())
    d = next(c for c in out.columns if c.name == "listing_date")
    assert d.semantic_type == "datetime" and d.min_value < d.max_value


# ---- detect_task_type -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("values", "expected", "alts"),
    [
        ([0, 1] * 50, "binary", []),
        (["a", "b", "c"] * 40, "multiclass", []),
        (list(np.linspace(0, 10, 200)), "regression", []),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] * 40, "multiclass", ["regression"]),
    ],
)
def test_detect_task_type(values, expected, alts):
    ctx = ToolContext.from_frame(
        pl.DataFrame({"t": values, "x": range(len(values))}), target="t", scope="pre_split"
    )
    out = P.detect_task_type(ctx, P.DetectTaskTypeInput())
    assert (
        out.task_type == expected and out.alternatives == alts and out.confidence in {"high", "medium", "low"}
    )
    assert expected in out.summary


def test_detect_task_type_unusable_target():
    ctx = ToolContext.from_frame(pl.DataFrame({"t": [1] * 30, "x": range(30)}), scope="pre_split")
    out = P.detect_task_type(ctx, P.DetectTaskTypeInput(target="t"))
    assert out.task_type is None and "not usable" in out.summary


def test_detect_needs_a_target():
    ctx = ToolContext.from_frame(pl.DataFrame({"x": [1, 2, 3]}), scope="pre_split")
    with pytest.raises(ValueError, match="needs a target"):
        P.detect_task_type(ctx, P.DetectTaskTypeInput())


# ---- suggest_targets --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("leaky_churn", "churned"),
        ("temporal_default", "defaulted"),
        ("imbalanced_fraud", "is_fraud"),
        ("clean_housing", "price"),
        ("id_numeric", "purchased"),
    ],
)
def test_suggest_targets_finds_the_real_target(bench_dir, name, expected):
    ctx = ToolContext.from_frame(read_table(bench_dir / f"{name}.csv"), scope="pre_split")
    out = P.suggest_targets(ctx, P.SuggestTargetsInput())
    assert out.candidates[0].column == expected, out.summary


def test_suggest_targets_uses_goal_text_and_skips_ids(bench_dir):
    ctx = ToolContext.from_frame(read_table(bench_dir / "id_numeric.csv"), scope="pre_split")
    out = P.suggest_targets(ctx, P.SuggestTargetsInput(goal_text="predict site_visits", top_n=10))
    assert out.candidates[0].column == "site_visits"
    assert "customer_id" not in [c.column for c in out.candidates]


# ---- target_distribution ----------------------------------------------------------------------------
def test_target_distribution_flags_heavy_imbalance(bench_dir):
    out = P.target_distribution(_ctx(bench_dir, "imbalanced_fraud", "is_fraud"), P.TargetDistributionInput())
    assert out.task_type == "binary" and out.minority_share == pytest.approx(0.03, abs=0.002)
    assert out.imbalance_ratio > 30
    (issue,) = [i for i in out.issues if i.kind == "class_imbalance"]
    assert issue.severity == "high" and "HEAVY" in out.summary
    assert sum(c.count for c in out.classes) == 8000


def test_target_distribution_balanced_has_no_imbalance_issue(bench_dir):
    out = P.target_distribution(_ctx(bench_dir, "ticket_multiclass", "category"), P.TargetDistributionInput())
    assert out.task_type == "multiclass" and not [i for i in out.issues if i.kind == "class_imbalance"]
    assert len(out.classes) == 3


def test_target_distribution_regression_has_stats_not_classes(bench_dir):
    out = P.target_distribution(_ctx(bench_dir, "clean_housing", "price"), P.TargetDistributionInput())
    assert out.classes == [] and out.numeric.mean > 0 and out.numeric.std > 0
    assert out.issues == [] and out.max_severity is None


def test_target_distribution_reports_missing_target():
    df = pl.DataFrame({"x": range(40), "y": [0, 1] * 18 + [None] * 4})
    out = P.target_distribution(
        ToolContext.from_frame(df, target="y", task_type="binary"), P.TargetDistributionInput()
    )
    assert out.n_missing == 4 and any(i.kind == "missing_target" for i in out.issues)


# ---- association_with_target ------------------------------------------------------------------------
def test_association_ranks_the_planted_leak_first(bench_dir):
    out = P.association_with_target(_ctx(bench_dir, "leaky_churn", "churned"), P.AssociationInput())
    assert out.rows[0].column == "churn_risk_score"
    top, rest = out.rows[0], out.rows[1:]
    assert top.association > 0.9 and top.mutual_info > 5 * max(r.mutual_info for r in rest)
    kinds = {r.column: r.association_kind for r in out.rows}
    assert kinds["contract"] == "cramers_v" and kinds["tenure_months"] == "eta"
    assert all(0.0 <= r.association <= 1.0 and r.mutual_info >= 0 for r in out.rows)


def test_association_regression_uses_pearson_and_eta(bench_dir):
    out = P.association_with_target(_ctx(bench_dir, "clean_housing", "price"), P.AssociationInput())
    by = {r.column: r for r in out.rows}
    assert out.rows[0].column == "sqft" and by["sqft"].signed_correlation > 0.4
    assert by["age_years"].signed_correlation < 0
    assert by["neighborhood"].association_kind == "eta"
    assert by["sqft"].association_kind == "abs_pearson"


def test_association_known_cramers_v_perfect_dependence():
    n = 400
    rng = np.random.default_rng(0)
    cat = rng.choice(["a", "b"], n)
    df = pl.DataFrame(
        {"cat": cat.tolist(), "noise": rng.choice(["p", "q"], n).tolist(), "y": (cat == "a").astype(int)}
    )
    out = P.association_with_target(
        ToolContext.from_frame(df, target="y", task_type="binary"), P.AssociationInput()
    )
    by = {r.column: r for r in out.rows}
    assert by["cat"].association > 0.95 and by["noise"].association < 0.15


def test_association_skips_text_and_constant_columns():
    n = 120
    df = pl.DataFrame(
        {
            "txt": [f"free text with several words {i}" for i in range(n)],
            "const": [1] * n,
            "x": list(range(n)),
            "y": [0, 1] * (n // 2),
        }
    )
    out = P.association_with_target(
        ToolContext.from_frame(df, target="y", task_type="binary"), P.AssociationInput()
    )
    assert set(out.skipped) == {"txt", "const"} and [r.column for r in out.rows] == ["x"]


def test_association_is_deterministic(bench_dir):
    a = P.association_with_target(_ctx(bench_dir, "leaky_churn", "churned"), P.AssociationInput())
    b = P.association_with_target(_ctx(bench_dir, "leaky_churn", "churned"), P.AssociationInput())
    assert [r.model_dump() for r in a.rows] == [r.model_dump() for r in b.rows]


def test_association_refuses_pre_split_data(bench_dir):
    with pytest.raises(ScopeError):
        P.association_with_target(
            _ctx(bench_dir, "leaky_churn", "churned", scope="pre_split"), P.AssociationInput()
        )


def test_outputs_serialize_to_compact_json(bench_dir):
    ctx = _ctx(bench_dir, "leaky_churn", "churned")
    out = P.profile_dataset(ctx, P.ProfileDatasetInput())
    assert out.model_dump_json() and len(out.summary) < 500
    assert out.output_id


def test_association_handles_a_feature_filled_only_for_one_class():
    # regression test: after masking missing values the target is constant -> corrcoef used to divide by zero
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 100)
    post = np.where(y == 1, rng.normal(size=200), np.nan)
    df = pl.DataFrame({"post": post, "x": rng.normal(size=200), "y": y})
    out = P.association_with_target(
        ToolContext.from_frame(df, target="y", task_type="binary"), P.AssociationInput()
    )
    row = next(r for r in out.rows if r.column == "post")
    assert (
        row.signed_correlation is None and row.mutual_info > 0.3
    )  # missingness itself is highly informative
