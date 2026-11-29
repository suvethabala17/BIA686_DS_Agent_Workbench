from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import pytest

from dsagent.core.config import RunLimits
from dsagent.core.loading import (
    LoadError,
    infer_column_meta,
    infer_task_type,
    load_dataset,
    read_table,
    sample_to_limit,
)
from tests.conftest import small_frame


def _types(df: pl.DataFrame) -> dict[str, str]:
    return {c.name: c.semantic_type for c in infer_column_meta(df)}


def test_csv_parquet_excel_load_the_same_data(tmp_path):
    df = small_frame(60)
    df.write_csv(tmp_path / "a.csv")
    df.write_parquet(tmp_path / "a.parquet")
    df.write_excel(tmp_path / "a.xlsx")
    for name in ("a.csv", "a.parquet", "a.xlsx"):
        got = read_table(tmp_path / name)
        assert got.shape == df.shape, name
        assert got.columns == df.columns, name
        assert got["y"].to_list() == df["y"].to_list(), name


def test_sha256_matches_file_bytes(small_csv):
    res = load_dataset(small_csv)
    assert res.dataset.sha256 == hashlib.sha256(small_csv.read_bytes()).hexdigest()
    assert res.dataset.filename == "small.csv"


def test_semantic_types_including_id_like_and_datetime():
    n = 300
    rng = np.random.default_rng(1)
    df = pl.DataFrame(
        {
            "customer_id": (100000 + rng.choice(900000, n, replace=False)).tolist(),  # numeric-looking id
            "row_no": list(range(n)),  # dense counter
            "age": rng.integers(18, 80, n).tolist(),
            "income": rng.normal(50000, 9000, n).tolist(),
            "city": rng.choice(["x", "y", "z", "w"], n).tolist(),
            "is_member": rng.choice(["yes", "no"], n).tolist(),
            "signup": [f"2023-{1 + i % 12:02d}-{1 + i % 27:02d}" for i in range(n)],
            "comment": [f"this is free text number {i} with many different words" for i in range(n)],
            "uuid_str": [f"u-{i:06d}" for i in range(n)],
            "mixed": [str(i) if i % 10 else "N/A" for i in range(n)],
        }
    )
    t = _types(df.with_columns(pl.col("signup")))
    assert t["customer_id"] == "id_like"
    assert t["row_no"] == "id_like"
    assert t["age"] == "numeric" and t["income"] == "numeric"
    assert t["city"] == "categorical"
    assert t["is_member"] == "boolean"
    assert t["comment"] == "text"
    assert t["uuid_str"] == "id_like"
    assert t["mixed"] == "unknown"


def test_iso_date_strings_become_datetime_on_load(tmp_path):
    p = tmp_path / "d.parquet"  # strings in parquet: the loader must still detect dates
    pl.DataFrame(
        {"when": [f"2024-0{1 + i % 9}-1{i % 9}" for i in range(50)], "v": list(range(50))}
    ).write_parquet(p)
    res = load_dataset(p)
    assert res.dataset.columns[0].semantic_type == "datetime"
    assert res.df["when"].dtype in (pl.Datetime, pl.Date) or str(res.df["when"].dtype).startswith("Datetime")


def test_csv_dates_are_parsed(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("d,v\n" + "\n".join(f"2024-01-{1 + i % 28:02d},{i}" for i in range(40)), encoding="utf-8")
    assert load_dataset(p).dataset.columns[0].semantic_type == "datetime"


def test_missing_and_unique_counts():
    df = pl.DataFrame({"a": [1, 2, None, 2, None, 5] * 5})
    (meta,) = infer_column_meta(df)
    assert meta.n_missing == 10 and meta.n_unique == 3


def test_sampling_above_max_rows_is_seeded_stratified_and_warns(tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    y = (rng.random(n) < 0.1).astype(int)
    p = tmp_path / "big.csv"
    pl.DataFrame({"x": rng.normal(size=n), "y": y}).write_csv(p)
    lim = RunLimits.model_validate({"data": {"max_rows": 1000}})
    a = load_dataset(p, limits=lim, target="y")
    b = load_dataset(p, limits=lim, target="y")
    assert a.dataset.n_rows_original == n and a.dataset.n_rows_used == 1000 and a.dataset.sampled
    assert [w.code for w in a.warnings] == ["SAMPLED_ROWS"]
    assert "stratified" in a.warnings[0].message
    assert a.df.equals(b.df)  # same seed -> same sample
    assert abs(a.df["y"].mean() - y.mean()) < 0.01  # class share preserved
    c = load_dataset(p, limits=lim, target="y", seed=7)
    assert not a.df.equals(c.df)  # different seed -> different sample


def test_no_sampling_and_no_warning_under_limit(small_csv):
    res = load_dataset(small_csv, target="y")
    assert not res.dataset.sampled and res.warnings == []


def test_sampling_preserves_row_order():
    df = pl.DataFrame({"i": list(range(1000)), "y": [0, 1] * 500})
    out = sample_to_limit(df, 100, seed=3, target="y", stratify=True)
    assert out["i"].to_list() == sorted(out["i"].to_list())


def test_random_sampling_for_regression_target(tmp_path):
    p = tmp_path / "r.csv"
    pl.DataFrame({"x": np.arange(2000.0), "y": np.arange(2000.0) * 1.5}).write_csv(p)
    lim = RunLimits.model_validate({"data": {"max_rows": 500}})
    res = load_dataset(p, limits=lim, target="y")
    assert res.dataset.task_type == "regression" and "random" in res.warnings[0].message


def test_limits_are_enforced(tmp_path):
    wide = tmp_path / "wide.csv"
    pl.DataFrame({f"c{i}": [1, 2, 3] for i in range(12)}).write_csv(wide)
    with pytest.raises(LoadError, match="columns exceeds"):
        load_dataset(wide, limits=RunLimits.model_validate({"data": {"max_columns": 10}}))
    with pytest.raises(LoadError, match="MB"):
        load_dataset(wide, limits=RunLimits.model_validate({"data": {"max_upload_mb": 0}}))


def test_bad_inputs_raise_clear_errors(tmp_path, small_csv):
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    with pytest.raises(LoadError, match="Unsupported"):
        load_dataset(bad)
    with pytest.raises(LoadError, match="not found"):
        load_dataset(tmp_path / "nope.csv")
    with pytest.raises(LoadError, match="target"):
        load_dataset(small_csv, target="missing")
    empty = tmp_path / "e.csv"
    empty.write_text("a,b\n")
    with pytest.raises(LoadError):
        load_dataset(empty)


def test_infer_task_type_cases():
    assert infer_task_type(pl.Series([0, 1] * 20))[0] == "binary"
    assert infer_task_type(pl.Series(["a", "b", "c"] * 20))[0] == "multiclass"
    assert infer_task_type(pl.Series(np.linspace(0, 1, 100)))[0] == "regression"
    assert infer_task_type(pl.Series([1, 2, 3, 4, 5] * 40))[0] == "multiclass"  # few ints, many rows
    assert infer_task_type(pl.Series(list(range(500))))[0] == "regression"
    assert infer_task_type(pl.Series([1] * 10))[0] is None
    assert infer_task_type(pl.Series([f"s{i}" for i in range(200)]))[0] is None  # too many classes
    assert infer_task_type(pl.Series([None, None], dtype=pl.Int64))[0] is None
