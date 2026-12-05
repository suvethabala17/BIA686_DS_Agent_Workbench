"""The benchmark generators: deterministic, offline, and the manifest tells the truth about what is planted.

Ground truth is verified straight from the data with plain NumPy/polars,
independently of the tools under test.
"""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import pytest

from dsagent.evals.benchmarks import BASE_SEED, GENERATORS, Manifest, generate_all, load_manifest


def _df(bench_dir, manifest, name) -> pl.DataFrame:
    return pl.read_csv(bench_dir / manifest.get(name).file, infer_schema_length=None, try_parse_dates=True)


def test_at_least_six_datasets_one_control_and_one_manifest(bench_dir, manifest):
    prediction = manifest.prediction()
    assert len(prediction) >= 6 and len(prediction) == len(GENERATORS)
    assert len(manifest.clustering()) == 3
    assert len(manifest.datasets) == len(GENERATORS) + len(manifest.clustering())
    assert (bench_dir / "manifest.json").exists()
    controls = [d for d in manifest.datasets if d.clean_control]
    assert [d.name for d in controls] == ["clean_housing"] and controls[0].planted == []
    assert controls[0].task_type == "regression"
    for d in prediction:
        assert (bench_dir / d.file).exists()
        assert d.planted or d.clean_control  # every non-control dataset plants at least one problem


def test_generation_is_deterministic_byte_for_byte(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate_all(a)
    generate_all(b)
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert (
            hashlib.sha256((a / n).read_bytes()).hexdigest()
            == hashlib.sha256((b / n).read_bytes()).hexdigest()
        ), n


def test_a_different_seed_changes_the_data(tmp_path):
    generate_all(tmp_path / "a")
    generate_all(tmp_path / "b", base_seed=BASE_SEED + 1)
    assert (tmp_path / "a" / "leaky_churn.csv").read_bytes() != (
        tmp_path / "b" / "leaky_churn.csv"
    ).read_bytes()


def test_manifest_roundtrips_and_is_strict(bench_dir, manifest):
    assert load_manifest(bench_dir) == manifest
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest
    with pytest.raises(ValueError):
        Manifest.model_validate({"datasets": [], "unexpected": 1})


def test_every_planted_column_and_target_exists_in_the_file(bench_dir, manifest):
    for spec in manifest.datasets:
        df = _df(bench_dir, manifest, spec.name)
        assert df.height == spec.n_rows, spec.name
        if spec.task_type == "clustering":
            assert spec.target is None and (bench_dir / spec.labels_file).exists()
        else:
            assert spec.target in df.columns
        if spec.time_column:
            assert spec.time_column in df.columns
        for prob in spec.planted:
            assert set(prob.columns) <= set(df.columns), prob.id
            assert prob.detected_by, f"{prob.id} has no expected detector"


def test_planted_leaky_column_really_is_the_target_plus_small_noise(bench_dir, manifest):
    df = _df(bench_dir, manifest, "leaky_churn")
    # corr(y, y + N(0, 0.15)) = sd_y / sqrt(sd_y^2 + 0.15^2) ~ 0.95 for a ~34% positive rate
    assert np.corrcoef(df["churn_risk_score"], df["churned"])[0, 1] > 0.94
    assert (df["churn_risk_score"] - df["churned"]).std() < 0.2


def test_planted_post_event_column_only_exists_after_the_event(bench_dir, manifest):
    df = _df(bench_dir, manifest, "temporal_default")
    pos, neg = df.filter(pl.col("defaulted") == 1), df.filter(pl.col("defaulted") == 0)
    assert pos["collections_date"].null_count() == 0 and neg["collections_date"].null_count() == neg.height
    assert (pos["collections_date"] > pos["application_date"]).all()


def test_planted_id_column_is_unique_and_numeric_looking(bench_dir, manifest):
    df = _df(bench_dir, manifest, "id_numeric")
    assert df["customer_id"].dtype.is_integer() and df["customer_id"].n_unique() == df.height
    assert df["customer_id"].min() >= 100_000


def test_planted_duplicates_constant_and_mixed_type(bench_dir, manifest):
    df = _df(bench_dir, manifest, "messy_retail")
    assert 0.08 <= (df.height - df.unique().height) / df.height <= 0.12
    assert df["store_country"].n_unique() == 1
    col = df["discount_pct"]
    assert col.dtype == pl.String
    parsed = col.cast(pl.Float64, strict=False)
    assert 0.01 < parsed.null_count() / df.height < 0.06 and col.null_count() == 0


def test_planted_imbalance_is_three_percent(bench_dir, manifest):
    df = _df(bench_dir, manifest, "imbalanced_fraud")
    assert df["is_fraud"].mean() == pytest.approx(0.03, abs=1e-9)


def test_planted_high_cardinality_and_outliers(bench_dir, manifest):
    df = _df(bench_dir, manifest, "ticket_multiclass")
    assert df["zip_code"].n_unique() > 200
    r = df["response_time_min"].to_numpy()
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    assert (np.abs(0.6745 * (r - med) / mad) > 3.5).mean() > 0.015


def test_control_has_no_planted_structure(bench_dir, manifest):
    df = _df(bench_dir, manifest, "clean_housing")
    assert df.unique().height == df.height  # no duplicates
    assert all(df[c].n_unique() > 1 for c in df.columns)  # nothing constant
    others = [c for c in df.columns if c not in ("price", "listing_date") and df[c].dtype.is_numeric()]
    for c in others:  # no single feature explains the target almost perfectly
        x = df[c].fill_null(df[c].median()).to_numpy()
        assert abs(np.corrcoef(x, df["price"].to_numpy())[0, 1]) < 0.8, c
    assert df["condition_score"].null_count() > 0  # benign missingness is present on purpose


def test_generators_need_no_network(monkeypatch, tmp_path):
    import socket

    def blocked(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    generate_all(tmp_path)
