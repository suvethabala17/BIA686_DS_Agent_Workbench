"""Feature DSL: only allowed transforms, validation, no leakage inside folds, derived columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pydantic import ValidationError

from dsagent.core.context import ToolContext
from dsagent.tools import features as F
from tests.conftest import small_frame


def spec(*steps, **kw) -> F.FeatureSpec:
    return F.FeatureSpec(steps=list(steps), **kw)


def rich_ctx(n: int = 300, seed: int = 1) -> ToolContext:
    rng = np.random.default_rng(seed)
    df = pl.DataFrame(
        {
            "a": rng.normal(10, 2, n),
            "b": rng.uniform(1, 5, n),
            "cat": rng.choice(["u", "v", "w"], n).tolist(),
            "when": pl.Series(np.datetime64("2023-01-01") + rng.integers(0, 400, n).astype("timedelta64[D]")),
            "y": rng.integers(0, 2, n),
        }
    )
    return ToolContext.from_frame(df, target="y", task_type="binary")


# ---- the DSL only allows listed transforms
# --------------------------------------------------------------------
def test_unknown_op_and_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        F.FeatureSpec.model_validate({"steps": [{"op": "python", "code": "__import__('os')"}]})
    with pytest.raises(ValidationError):
        F.FeatureSpec.model_validate({"steps": [{"op": "log", "columns": ["a"], "expr": "x**2"}]})
    with pytest.raises(ValidationError):
        F.FeatureSpec.model_validate({"steps": [{"op": "drop", "columns": []}]})


def test_spec_round_trips_through_json_and_id_ignores_description():
    s = spec(F.LogOp(columns=["a"]), F.RatioOp(numerator="a", denominator="b"), description="first")
    again = F.FeatureSpec.model_validate_json(s.model_dump_json())
    assert again == s
    assert s.spec_id == s.model_copy(update={"description": "other"}).spec_id
    assert s.spec_id != spec(F.LogOp(columns=["b"])).spec_id


# ---- validate_feature_spec
# ------------------------------------------------------------------------------------
def v(ctx, s):
    return F.validate_feature_spec(ctx, F.ValidateSpecInput(spec=s))


def test_validate_accepts_a_good_spec():
    ctx = rich_ctx()
    out = v(
        ctx,
        spec(
            F.LogOp(columns=["a"]),
            F.RatioOp(numerator="a", denominator="b", name="ab"),
            F.InteractionOp(columns=["a", "b"]),
            F.DatetimePartsOp(columns=["when"], parts=["month", "dayofweek"]),
            F.TargetEncodeOp(columns=["cat"]),
            F.ScaleOp(columns=["ab"], method="robust"),
        ),
    )
    assert out.valid and out.errors == []


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        (spec(F.LogOp(columns=["nope"])), "unknown column 'nope'"),
        (spec(F.LogOp(columns=["cat"])), "not numeric"),
        (spec(F.LogOp(columns=["y"])), "target"),
        (spec(F.OneHotOp(columns=["a"])), "categorical"),
        (spec(F.DatetimePartsOp(columns=["a"])), "not datetime"),
        (spec(F.OneHotOp(columns=["cat"]), F.TargetEncodeOp(columns=["cat"])), "both one-hot and target"),
        (spec(F.RatioOp(numerator="a", denominator="cat")), "not numeric"),
        (spec(F.RatioOp(numerator="a", denominator="b", name="a")), "already exists"),
        (spec(F.ImputeOp(columns=["a"], strategy="constant")), "needs fill_value"),
        (spec(F.DropOp(columns=["y"])), "target cannot be dropped"),
        (spec(F.DropOp(columns=["a"]), F.LogOp(columns=["a"])), "dropped but also used"),
        (spec(F.ScaleOp(columns=["a"]), F.ScaleOp(columns=["a"])), "more than one scale"),
    ],
)
def test_validate_reports_every_kind_of_problem(bad, fragment):
    out = v(rich_ctx(), bad)
    assert not out.valid and any(fragment in e for e in out.errors), out.errors


def test_validate_lists_all_errors_not_just_the_first():
    out = v(rich_ctx(), spec(F.LogOp(columns=["nope"]), F.OneHotOp(columns=["a"])))
    assert len(out.errors) == 2


# ---- build_pipeline / defaults
# ------------------------------------------------------------------------------------
def test_build_pipeline_defaults_and_derived_columns():
    ctx = rich_ctx()
    s = spec(
        F.LogOp(columns=["a"]),
        F.RatioOp(numerator="a", denominator="b"),
        F.InteractionOp(columns=["a", "b"], name="a_b"),
        F.DropOp(columns=["b"]),
    )
    out = F.build_pipeline(ctx, F.BuildPipelineInput(spec=s))
    names = set(out.feature_names)
    assert {"a", "a_per_b", "a_b", "when_year", "when_month", "when_dayofweek"} <= names
    assert {"cat_u", "cat_v", "cat_w"} <= names
    assert "b" not in names and "when" not in names  # dropped / replaced by parts
    assert out.n_features_out == len(out.feature_names)
    assert "impute" in out.fitted_inside_cv_fold and "onehot" in out.fitted_inside_cv_fold
    assert out.dropped_columns == ["b"]


def test_text_and_id_columns_are_skipped_by_default():
    df = small_frame().with_columns(pl.Series("row_id", list(range(400))))
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    out = F.build_pipeline(ctx, F.BuildPipelineInput())
    assert [s.column for s in out.skipped] == ["row_id"] and "row_id" not in out.feature_names


def test_auto_default_off_uses_only_named_columns():
    ctx = rich_ctx()
    out = F.build_pipeline(ctx, F.BuildPipelineInput(spec=spec(F.ScaleOp(columns=["a"]), auto_default=False)))
    assert out.feature_names == ["a"]


def test_high_cardinality_categorical_is_target_encoded_by_default():
    rng = np.random.default_rng(0)
    n = 600
    df = pl.DataFrame(
        {
            "zip": [f"z{i}" for i in rng.integers(0, 60, n)],
            "x": rng.normal(size=n),
            "y": rng.integers(0, 2, n),
        }
    )
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    out = F.build_pipeline(ctx, F.BuildPipelineInput())
    assert out.target_encoded_columns == ["zip"] and out.onehot_columns == []


# ---- stateless derived columns
# ---------------------------------------------------------------------------------------
def test_derived_columns_values():
    X = pd.DataFrame(
        {
            "a": [4.0, 9.0, -1.0, np.nan],
            "b": [2.0, 0.0, 5.0, 1.0],
            "t": pd.to_datetime(["2024-03-05", "2024-12-31", None, "2023-01-01"]),
        }
    )
    d = F.DerivedColumns(
        log=("a",),
        ratios=(("r", "a", "b"),),
        interactions=(("ab", ("a", "b")),),
        datetime_parts=(("t", ("year", "month", "dayofweek")),),
        drop=("b",),
    )
    out = d.fit_transform(X)
    assert "b" not in out and "t" not in out
    assert out.loc[0, "r"] == pytest.approx(
        2.0
    )  # ratios use the ORIGINAL columns (4 / 2), not the logged one
    assert out.loc[0, "ab"] == pytest.approx(8.0)
    assert np.isnan(out.loc[1, "r"])  # division by zero -> NaN, not inf
    assert out.loc[0, "a"] == pytest.approx(np.log1p(4.0)) and out.loc[2, "a"] == 0.0  # clipped at 0
    assert out["t_year"].tolist()[:2] == [2024.0, 2024.0] and np.isnan(out.loc[2, "t_year"])
    assert out.loc[0, "t_month"] == 3 and out.loc[0, "t_dayofweek"] == 1  # Tuesday


# ---- nothing leaks inside a fold
# --------------------------------------------------------------------------------------
def test_fitted_steps_learn_from_the_training_rows_only():
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, None, 100.0, 100.0], "y": [0, 1, 0, 1, 0, 1]})
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    pipe, _ = F.make_pipeline(spec(F.ImputeOp(columns=["a"], strategy="median")), ctx.columns, "y")
    X = F.to_model_frame(df, ["a"], {"a": "numeric"})
    pipe.fit(X.iloc[:4], np.array([0, 1, 0, 1]))  # train rows only: [1, 2, 3, nan] -> median 2
    out = pipe.transform(X.iloc[[3]])
    assert out[0, 0] == pytest.approx(
        2.0
    )  # not the full-data median (3.0), which would use the held-out 100s


def test_target_encoding_is_cross_fitted_so_a_row_never_sees_its_own_label():
    rng = np.random.default_rng(3)
    n = 1000
    df = pl.DataFrame({"zip": [f"z{i}" for i in rng.integers(0, 200, n)], "y": rng.integers(0, 2, n)})
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    pipe, _ = F.make_pipeline(spec(F.TargetEncodeOp(columns=["zip"], smooth=1.0)), ctx.columns, "y", seed=0)
    X = F.to_model_frame(df, ["zip"], {"zip": "categorical"})
    y = df["y"].to_numpy()
    enc = pipe.fit_transform(X, y)[:, 0]
    # naive in-sample mean encoding would correlate strongly with y (each level has ~5 rows); cross-fitting
    # does not
    naive = pd.Series(y).groupby(df["zip"].to_numpy()).transform("mean").to_numpy()
    assert abs(np.corrcoef(naive, y)[0, 1]) > 0.4
    assert abs(np.corrcoef(enc, y)[0, 1]) < 0.15


# ---- drop_columns
# ---------------------------------------------------------------------------------------------------------
def test_drop_columns_extends_the_spec_and_guards_target():
    ctx = rich_ctx()
    out = F.drop_columns(ctx, F.DropColumnsInput(columns=["a"]))
    assert out.dropped == ["a"] and isinstance(out.spec.steps[0], F.DropOp)
    again = F.drop_columns(ctx, F.DropColumnsInput(columns=["a", "b"], spec=out.spec))
    assert again.dropped == ["b"]  # 'a' was already dropped
    assert v(ctx, again.spec).valid
    with pytest.raises(ValueError, match="target"):
        F.drop_columns(ctx, F.DropColumnsInput(columns=["y"]))
    with pytest.raises(ValueError, match="Unknown"):
        F.drop_columns(ctx, F.DropColumnsInput(columns=["zzz"]))


# ---- evaluate_feature_set_cv
# ------------------------------------------------------------------------------------------------
def test_evaluate_feature_set_cv_compares_two_specs_on_the_same_folds(train_ctx):
    out = F.evaluate_feature_set_cv(
        train_ctx,
        F.EvalFeatureSetInput(
            spec=spec(),
            compare_to=spec(F.DropOp(columns=["x"])),  # x is the only informative feature
            family="lightgbm",
            params={"n_estimators": 30},
            folds=3,
        ),
    )
    assert out.metric == "roc_auc" and out.scheme == "stratified_kfold"
    assert out.delta > 0.1 and "better" in out.verdict and "more than one standard error" in out.verdict
    assert out.scored.mean > out.compared.mean


def test_scale_numeric_override_makes_linear_features_standardized():
    ctx = rich_ctx()
    pipe, res = F.make_pipeline(spec(), ctx.columns, "y", scale_numeric=True)
    assert all(scaler == "standard" for *_, scaler in res.numeric)
    X = F.to_model_frame(
        ctx.df, [c.name for c in ctx.columns if c.name != "y"], {c.name: c.semantic_type for c in ctx.columns}
    )
    out = pipe.fit_transform(X, ctx.df["y"].to_numpy())
    names = F.feature_names(pipe)
    col = out[:, names.index("a")]
    assert col.mean() == pytest.approx(0, abs=1e-9) and col.std() == pytest.approx(1, abs=1e-9)
