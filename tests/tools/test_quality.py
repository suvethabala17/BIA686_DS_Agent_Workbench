"""Unit tests for each quality/leakage tool on small frames with a KNOWN answer."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dsagent.core.context import ScopeError, ToolContext
from dsagent.tools import quality as Q

N = 600


def _rng(seed=0):
    return np.random.default_rng(seed)


def _ctx(df, target=None, task="binary", **kw):
    return ToolContext.from_frame(df, target=target, task_type=task if target else None, **kw)


def _binary(n=N, seed=0):
    rng = _rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(size=n) > 0).astype(int)  # honest, moderately predictive
    return rng, x, y


def _kinds(out):
    return [i.kind for i in out.issues]


# ---- duplicates --------------------------------------------------------------------------------------
def test_duplicates_counts_extra_copies():
    base = pl.DataFrame({"a": range(100), "b": [i % 7 for i in range(100)]})
    df = pl.concat([base, base.head(5)])
    out = Q.duplicates(_ctx(df), Q.DuplicatesInput())
    assert out.n_duplicate_rows == 5 and out.n_duplicate_groups == 5 and out.n_rows == 105
    assert out.pct_duplicate == pytest.approx(5 / 105, abs=1e-5)
    assert out.issues[0].kind == "duplicate_rows" and out.issues[0].severity == "medium"  # 4.8%


def test_duplicates_severity_scales_and_clean_frame_is_clean():
    base = pl.DataFrame({"a": range(100)})
    assert Q.duplicates(_ctx(base), Q.DuplicatesInput()).issues == []
    assert (
        Q.duplicates(_ctx(pl.concat([base, base.head(10)])), Q.DuplicatesInput()).issues[0].severity == "high"
    )
    assert (
        Q.duplicates(_ctx(pl.concat([base, base.head(1)])), Q.DuplicatesInput()).issues[0].severity == "low"
    )


def test_duplicates_flags_conflicting_targets_and_exclude_columns():
    df = pl.DataFrame({"a": [1, 1, 2, 3] * 10, "y": [0, 1, 0, 1] * 10})
    out = Q.duplicates(_ctx(df, "y"), Q.DuplicatesInput())
    assert out.n_conflicting_target_groups == 1 and "conflicting_duplicates" in _kinds(out)
    df2 = pl.DataFrame({"id": range(50), "a": [1, 2] * 25})
    assert Q.duplicates(_ctx(df2), Q.DuplicatesInput()).n_duplicate_rows == 0
    assert Q.duplicates(_ctx(df2), Q.DuplicatesInput(exclude_columns=["id"])).n_duplicate_rows == 48


# ---- constant_and_near_constant ----------------------------------------------------------------------
def test_constant_and_near_constant():
    rng = _rng()
    df = pl.DataFrame(
        {
            "const": ["US"] * N,
            "near": [1] * (N - 2) + [2, 3],
            "varied": rng.normal(size=N),
            "allnull": [None] * N,
            "y": [0, 1] * (N // 2),
        },
        schema_overrides={"allnull": pl.Float64},
    )
    out = Q.constant_and_near_constant(_ctx(df, "y"), Q.ConstantInput())
    by = {r.column: r for r in out.rows}
    assert (
        by["const"].kind == "constant"
        and by["near"].kind == "near_constant"
        and by["allnull"].kind == "constant"
    )
    assert "varied" not in by and "y" not in by  # the target is never reported
    assert {i.columns[0]: i.severity for i in out.issues} == {
        "const": "medium",
        "near": "low",
        "allnull": "medium",
    }


def test_near_constant_threshold_is_configurable():
    df = pl.DataFrame({"a": [0] * 95 + [1] * 5})
    assert Q.constant_and_near_constant(_ctx(df), Q.ConstantInput()).rows == []
    assert [
        r.column
        for r in Q.constant_and_near_constant(_ctx(df), Q.ConstantInput(near_constant_share=0.9)).rows
    ] == ["a"]


# ---- id_like_columns ---------------------------------------------------------------------------------
def test_id_like_columns_catches_numeric_ids_by_name_and_counter():
    rng = _rng()
    df = pl.DataFrame(
        {
            "order_id": (500000 + rng.choice(10**6, N, replace=False)).tolist(),
            "row": list(range(N)),
            "age": rng.integers(18, 90, N).tolist(),
            "income": rng.normal(5e4, 1e4, N).tolist(),
        }
    )
    out = Q.id_like_columns(_ctx(df), Q.IdLikeInput())
    assert {r.column for r in out.rows} == {"order_id", "row"}
    assert any("look like numbers" in reason for reason in out.rows[0].reasons)
    assert all(i.severity == "medium" for i in out.issues)


def test_id_like_does_not_flag_continuous_or_repeating_columns():
    rng = _rng()
    df = pl.DataFrame(
        {
            "income": rng.normal(size=N).tolist(),
            "zip": rng.integers(0, 50, N).tolist(),
            "name": rng.choice(["a", "b", "c"], N).tolist(),
        }
    )
    assert Q.id_like_columns(_ctx(df), Q.IdLikeInput()).issues == []


# ---- high_cardinality --------------------------------------------------------------------------------
def test_high_cardinality_threshold_and_severity():
    rng = _rng()
    df = pl.DataFrame(
        {
            "big": [f"c{i}" for i in rng.integers(0, 80, 2000)],
            "huge": [f"h{i}" for i in rng.integers(0, 400, 2000)],
            "small": rng.choice(list("abcdefghij"), 2000).tolist(),
        }
    )
    out = Q.high_cardinality(_ctx(df), Q.HighCardInput())
    assert {r.column for r in out.rows} == {"big", "huge"}
    sev = {i.columns[0]: i.severity for i in out.issues}
    assert sev == {"big": "low", "huge": "medium"}
    assert [r.column for r in Q.high_cardinality(_ctx(df), Q.HighCardInput(max_unique=5)).rows].count(
        "small"
    ) == 1


# ---- outliers ----------------------------------------------------------------------------------------
def test_outliers_flags_injected_extremes_but_not_clean_normal_data():
    rng = _rng()
    clean = rng.normal(100, 10, 2000)
    dirty = clean.copy()
    dirty[:60] = 100 + 10 * rng.choice([-1, 1], 60) * rng.uniform(15, 30, 60)  # 3% extreme
    out = Q.outliers(_ctx(pl.DataFrame({"clean": clean, "dirty": dirty})), Q.OutliersInput())
    assert [i.columns[0] for i in out.issues] == ["dirty"]
    row = next(r for r in out.rows if r.column == "dirty")
    assert row.pct_robust_z == pytest.approx(0.03, abs=0.005) and row.pct_iqr >= 0.03
    assert next(r for r in out.rows if r.column == "clean").pct_robust_z < 0.005
    assert out.issues[0].severity == "low"


def test_outliers_heavy_share_is_medium_and_constant_columns_are_skipped():
    rng = _rng()
    x = rng.normal(0, 1, 1000)
    x[:100] = 50
    out = Q.outliers(_ctx(pl.DataFrame({"x": x, "k": [3.0] * 1000})), Q.OutliersInput())
    assert out.issues[0].severity == "medium"
    k = next(r for r in out.rows if r.column == "k")
    assert k.n_iqr is None and k.n_robust_z is None  # zero IQR / zero MAD: undefined, not "0 outliers"


# ---- type_inconsistencies ----------------------------------------------------------------------------
def test_type_inconsistencies_mixed_numeric_text():
    vals = [str(i) for i in range(300)]
    for i in (3, 77, 150, 220, 290):
        vals[i] = ["N/A", "?", "none", "N/A", "?"][(i % 5)]
    out = Q.type_inconsistencies(_ctx(pl.DataFrame({"m": vals})), Q.TypeInconsistenciesInput())
    (issue,) = out.issues
    assert issue.kind == "mixed_type" and issue.columns == ["m"] and issue.severity == "medium"
    row = out.rows[0]
    assert row.n_non_numeric == 5 and row.n_numeric_like == 295
    assert set(row.odd_tokens) <= {"N/A", "?", "none"} and "N/A" in row.odd_tokens


def test_type_inconsistencies_label_variants_and_clean_columns():
    labels = ["Yes", "yes", "YES ", "No", "no"] * 60
    out = Q.type_inconsistencies(
        _ctx(
            pl.DataFrame(
                {"v": labels, "clean_text": ["a", "b", "c"] * 100, "nums": [str(i) for i in range(300)]}
            )
        ),
        Q.TypeInconsistenciesInput(),
    )
    assert [(i.kind, i.columns[0]) for i in out.issues] == [("label_variants", "v")]


# ---- single_feature_leakage_screen -------------------------------------------------------------------
def test_leakage_screen_flags_target_copy_and_spares_honest_feature():
    rng, x, y = _binary()
    df = pl.DataFrame({"honest": x, "noise": rng.normal(size=N), "leak": y + rng.normal(0, 0.1, N), "y": y})
    out = Q.single_feature_leakage_screen(_ctx(df, "y"), Q.LeakageScreenInput())
    assert [(i.columns[0], i.severity) for i in out.issues] == [("leak", "critical")]
    scores = {r.column: r.cv_score for r in out.rows}
    assert scores["leak"] > 0.99 and 0.6 < scores["honest"] < 0.95 and scores["noise"] < 0.6
    assert out.rows[0].column == "leak" and out.metric == "roc_auc" and out.folds == 5


def test_leakage_screen_catches_missingness_only_leak():
    rng, x, y = _binary()
    only_for_positives = np.where(y == 1, rng.normal(size=N), np.nan)
    out = Q.single_feature_leakage_screen(
        _ctx(pl.DataFrame({"post": only_for_positives, "x": x, "y": y}), "y"), Q.LeakageScreenInput()
    )
    assert [i.columns[0] for i in out.issues] == ["post"]


def test_leakage_screen_regression_and_multiclass():
    rng = _rng(3)
    x = rng.normal(size=N)
    y = 2 * x + rng.normal(size=N)
    reg = Q.single_feature_leakage_screen(
        _ctx(
            pl.DataFrame(
                {"copy": y * 3 + 1 + rng.normal(0, 0.05, N), "x": x, "n": rng.normal(size=N), "y": y}
            ),
            "y",
            "regression",
        ),
        Q.LeakageScreenInput(),
    )
    assert reg.metric == "r2" and [i.columns[0] for i in reg.issues] == ["copy"]
    cls = rng.choice(["a", "b", "c"], N)
    multi = Q.single_feature_leakage_screen(
        _ctx(
            pl.DataFrame({"proxy": cls.tolist(), "n": rng.normal(size=N), "y": cls.tolist()}),
            "y",
            "multiclass",
        ),
        Q.LeakageScreenInput(),
    )
    assert multi.metric == "balanced_accuracy" and [i.columns[0] for i in multi.issues] == ["proxy"]


def test_leakage_screen_is_deterministic_and_train_only():
    rng, x, y = _binary()
    df = pl.DataFrame({"x": x, "z": rng.normal(size=N), "y": y})
    a = Q.single_feature_leakage_screen(_ctx(df, "y"), Q.LeakageScreenInput())
    b = Q.single_feature_leakage_screen(_ctx(df, "y"), Q.LeakageScreenInput())
    assert [r.cv_score for r in a.rows] == [r.cv_score for r in b.rows]
    with pytest.raises(ScopeError):
        Q.single_feature_leakage_screen(_ctx(df, "y", scope="pre_split"), Q.LeakageScreenInput())


def test_leakage_screen_uses_limits_n_jobs_and_folds():
    ctx = _ctx(pl.DataFrame({"x": _binary()[1], "y": _binary()[2]}), "y")
    assert ctx.n_jobs == 2
    assert Q.single_feature_leakage_screen(ctx, Q.LeakageScreenInput(folds=3)).folds == 3


# ---- temporal_leakage_check --------------------------------------------------------------------------
def _temporal_frame(n=800, seed=0):
    rng = _rng(seed)
    base = np.datetime64("2022-01-01") + rng.integers(0, 700, n).astype("timedelta64[D]")
    y = (rng.random(n) < 0.3).astype(int)
    later = base + rng.integers(30, 300, n).astype("timedelta64[D]")
    return rng, base, later, y


def test_temporal_check_flags_post_event_date_as_critical():
    rng, base, later, y = _temporal_frame()
    post = (
        pl.Series(later)
        .to_frame("closed_date")
        .with_columns(pl.when(pl.Series(y) == 1).then(pl.col("closed_date")).otherwise(None))
    )
    df = pl.DataFrame({"start": pl.Series(base), "x": rng.normal(size=len(y)), "y": y}).hstack(post)
    out = Q.temporal_leakage_check(_ctx(df, "y", time_column="start"), Q.TemporalInput())
    (issue,) = out.issues
    assert issue.columns == ["closed_date"] and issue.severity == "critical"
    row = out.rows[0]
    assert row.after_reference_share == 1.0 and row.target_missingness_gap == 1.0 and row.name_hint


def test_temporal_check_benign_later_date_is_not_critical():
    rng, base, later, y = _temporal_frame()
    df = pl.DataFrame({"start": pl.Series(base), "last_seen": pl.Series(later), "y": y})
    out = Q.temporal_leakage_check(_ctx(df, "y", time_column="start"), Q.TemporalInput())
    assert [i.severity for i in out.issues] == ["low"]  # later than start, but known at prediction time


def test_temporal_check_without_reference_uses_gap_and_name_only():
    rng, base, later, y = _temporal_frame()
    gap = (
        pl.Series(later)
        .to_frame("d")
        .with_columns(pl.when(pl.Series(y) == 1).then(pl.col("d")).otherwise(None))
    )
    df = pl.DataFrame({"x": rng.normal(size=len(y)), "y": y}).hstack(gap.rename({"d": "event_ts"}))
    out = Q.temporal_leakage_check(_ctx(df, "y"), Q.TemporalInput())
    assert out.reference_column is None and [i.severity for i in out.issues] == ["high"]
    assert out.rows[0].after_reference_share is None


def test_temporal_check_with_no_datetime_columns_and_bad_reference():
    _, x, y = _binary()
    ctx = _ctx(pl.DataFrame({"x": x, "y": y}), "y")
    assert Q.temporal_leakage_check(ctx, Q.TemporalInput()).issues == []
    with pytest.raises(ValueError, match="Reference column"):
        Q.temporal_leakage_check(ctx, Q.TemporalInput(reference_column="nope"))


# ---- target_proxy_names ------------------------------------------------------------------------------
def test_target_proxy_names_are_labeled_possible_and_capped_at_medium():
    cols = {"churn_flag": 1, "is_churned": 1, "refund_amount": 1, "tenure": 1, "region": 1, "churned": 1}
    out = Q.target_proxy_names(
        _ctx(pl.DataFrame({k: [0, 1] * 10 for k in cols}), "churned"), Q.ProxyNamesInput()
    )
    got = {i.columns[0]: i.severity for i in out.issues}
    assert got == {"churn_flag": "medium", "is_churned": "medium", "refund_amount": "low"}
    assert all(i.confidence == "possible" and i.severity in {"low", "medium"} for i in out.issues)
    assert "possible" in out.summary


def test_target_proxy_names_camel_case_and_short_targets():
    df = pl.DataFrame(
        {"ChurnScore": [1, 2] * 5, "Churned": [0, 1] * 5, "x_y_ratio": [1, 2] * 5, "other": [1, 2] * 5}
    )
    out = Q.target_proxy_names(_ctx(df, "Churned"), Q.ProxyNamesInput())
    assert [i.columns[0] for i in out.issues] == ["ChurnScore"]


# ---- shared behavior ---------------------------------------------------------------------------------
def test_all_quality_outputs_have_short_summary_and_machine_readable_issues(bench_dir):
    from dsagent.core.loading import read_table
    from dsagent.evals.detection import run_issue_tools

    ctx = ToolContext.from_frame(read_table(bench_dir / "messy_retail.csv"), target="order_value")
    outs = run_issue_tools(ctx)
    assert len(outs) == 10
    for name, out in outs.items():
        assert out.output_id.startswith(name) and 0 < len(out.summary) < 400, name
        for i in out.issues:
            assert i.kind and i.severity in {"info", "low", "medium", "high", "critical"}
            assert i.confidence in {"measured", "possible"}
        assert out.model_dump_json()
