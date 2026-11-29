"""Regression tests for problems real data exposed in Phase 6 (see docs/REAL_DATA_RESULTS.md).

Each test names the dataset that broke. No network: the frames below reproduce the exact encodings.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from dsagent.core.context import ToolContext
from dsagent.core.loading import (
    clean_new_data,
    clean_table,
    load_dataset,
    normalize_na_tokens,
    parse_number_strings,
)
from dsagent.tools.features import FeatureSpec, bool_strings_to_float, to_model_frame
from dsagent.tools.modeling import TrainCVInput, train_cv


def _meta(df: pl.DataFrame, tmp_path, name="d.csv", **kw):
    p = tmp_path / name
    df.write_csv(p)
    return load_dataset(p, **kw)


# ---- telco_churn: TotalCharges is text with " " for new customers -------------------------------------------
def test_telco_total_charges_blank_strings_become_missing_numbers(tmp_path):
    vals = [f"{v:.2f}" for v in np.linspace(20, 8000, 60)]
    vals[3] = " "
    vals[10] = " "
    res = _meta(pl.DataFrame({"TotalCharges": vals, "Churn": ["Yes", "No"] * 30}), tmp_path, target="Churn")
    col = {c.name: c for c in res.dataset.columns}["TotalCharges"]
    assert col.semantic_type == "numeric" and col.n_missing == 2  # was "unknown" -> silently dropped
    assert [c.column for c in res.dataset.coercions] == ["TotalCharges"]
    assert any(w.code == "COERCED_TEXT_COLUMN" for w in res.warnings)


# ---- telco_churn: Yes/No flags are "boolean" but a float cast of the text crashed every model -------------------
def test_yes_no_text_flags_reach_the_model_as_numbers():
    s = pl.Series("Partner", ["Yes", "No", " yes ", "N", None, "maybe"])
    out = bool_strings_to_float(s)
    assert out[:4].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert np.isnan(out[4]) and np.isnan(out[5])
    frame = to_model_frame(pl.DataFrame({"Partner": ["Yes", "No"]}), ["Partner"], {"Partner": "boolean"})
    assert frame["Partner"].tolist() == [1.0, 0.0]


def test_train_cv_runs_on_yes_no_flags():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    df = pl.DataFrame(
        {"Partner": np.where(y == 1, "Yes", "No").tolist(), "x": rng.normal(size=200), "Churn": y.astype(str)}
    )
    ctx = ToolContext.from_frame(df, target="Churn", task_type="binary")
    out = train_cv(ctx, TrainCVInput(family="lightgbm", spec=FeatureSpec(), folds=3))
    assert out.mean is not None and out.mean > 0.9  # Partner carries the signal; it was a crash before


# ---- messy_adult: currency, accounting negatives, percentages, thousands separators -----------------------------
def test_parse_number_strings_handles_spreadsheet_formats():
    s = pl.Series("v", ["$1,234.50", "(1,200)", "12.5%", " 42 ", "-$3.00", "abc", None, "1,5"])
    got = parse_number_strings(s).to_list()
    assert got[:5] == [1234.5, -1200.0, 0.125, 42.0, -3.0]
    assert got[5] is None and got[6] is None
    assert got[7] is None  # "1,5" is not a thousands-separated number; never guess a decimal comma


def test_messy_columns_get_their_real_types(tmp_path):
    n = 60
    df = pl.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(n)],
            "gain": [f"${i * 1000:,.2f}" for i in range(n)],
            "weight": [f"{100000 + i * 3001:,}" for i in range(n)],
            "pct": [f"{i / 2:.1f}%" for i in range(n)],
            "signup": [
                ("2023-01-%02d", "01/%02d/2023", "%02d Jan 2023")[i % 3] % (i % 28 + 1) for i in range(n)
            ],
            "zip": [f"0{7000 + i}" for i in range(n)],  # leading zeros: a code, not a number
            "y": ["a", "b"] * (n // 2),
        }
    )
    res = _meta(df, tmp_path, target="y")
    types = {c.name: c.semantic_type for c in res.dataset.columns}
    assert types["customer_id"] == "id_like"
    assert types["gain"] == types["weight"] == types["pct"] == "numeric"
    assert types["signup"] == "datetime"
    assert types["zip"] != "numeric"
    kinds = {c.column: c.kind for c in res.dataset.coercions}
    assert kinds == {"gain": "numeric", "weight": "numeric", "pct": "numeric", "signup": "datetime"}


def test_slash_dates_pick_day_first_when_month_first_cannot_parse():
    df = pl.DataFrame({"d": ["25/12/2023", "13/01/2024", "01/02/2024", "28/02/2024"] * 10})
    out, coercions, _ = clean_table(df)
    assert out["d"].dtype == pl.Datetime("us")
    assert out["d"][0].month == 12 and out["d"][0].day == 25


# ---- blank / N/A / ? cells were counted as real category levels ---------------------------------------------------
def test_na_tokens_become_missing_and_whitespace_is_stripped():
    df = pl.DataFrame({"occ": ["Sales", " ", "", "N/A", "?", "  Tech ", "None"], "n": list(range(7))})
    out, counts = normalize_na_tokens(df)
    assert out["occ"].to_list() == ["Sales", None, None, None, None, "Tech", "None"]  # "None" is a real level
    assert counts == {"occ": 4}


def test_quoted_blanks_are_missing_too():
    # telco_churn as served by OpenML: the 11 blank TotalCharges cells are the 3-character text ' '
    out, counts = normalize_na_tokens(pl.DataFrame({"tc": ["29.85", "' '", '""', "'N/A'", "'abc'"]}))
    assert out["tc"].to_list() == ["29.85", None, None, None, "'abc'"]
    assert counts == {"tc": 3}


# ---- scoring new data replays the upload-time conversion exactly ------------------------------------------------
def test_new_data_is_converted_with_the_recorded_plan(tmp_path):
    train = pl.DataFrame({"amt": [f"${i:,}.00" for i in range(1000, 1060)], "y": ["a", "b"] * 30})
    res = _meta(train, tmp_path, target="y")
    new = pl.DataFrame({"amt": ["$5,000.00", " ", "$12"], "y": ["a", "b", "a"]})
    out = clean_new_data(new, res.dataset.coercions)
    assert out["amt"].to_list() == [5000.0, None, 12.0]


# ---- bank_marketing: the Feature Engineer's housing x loan interaction was rejected ("boolean, not numeric") --
def test_interaction_of_yes_no_flags_is_allowed_and_trains():
    from dsagent.tools.features import InteractionOp

    rng = np.random.default_rng(1)
    n = 240
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = (a & b) | (rng.random(n) < 0.1)
    df = pl.DataFrame(
        {
            "housing": np.where(a, "yes", "no").tolist(),
            "loan": np.where(b, "yes", "no").tolist(),
            "y": y.astype(str),
        }
    )
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    spec = FeatureSpec(steps=[InteractionOp(columns=["housing", "loan"])])
    out = train_cv(ctx, TrainCVInput(family="linear", spec=spec, folds=3))
    assert out.n_features_out == 3 and out.mean > 0.8


# ---- wide data and columns that are constant / empty in the TRAIN split (synthetic stress, Phase 6) -----------
def test_wide_data_keeps_the_agent_view_small(tmp_path):
    import json

    from dsagent.core.run import create_run

    rng = np.random.default_rng(0)
    n = 300
    df = pl.DataFrame({**{f"w{i:03d}": rng.normal(size=n) for i in range(300)}, "y": rng.integers(0, 2, n)})
    p = tmp_path / "wide.csv"
    df.write_csv(p)
    state = create_run(p, goal="predict y", target="y", runs_root=tmp_path / "runs", run_id="wide")
    view = state.view_for("data_auditor")
    assert view["dataset"]["columns_not_shown"] == 301 - 60
    assert len(json.dumps(view, default=str)) < 8000  # prompts stay small on 300 columns


def test_columns_constant_or_empty_in_train_do_not_break_cv():
    rng = np.random.default_rng(2)
    n = 200
    y = rng.integers(0, 2, n)
    df = pl.DataFrame(
        {
            "x": rng.normal(size=n) + y,
            "all_null": pl.Series([None] * n, dtype=pl.Float64),
            "one_level": ["a"] * n,
            "rare": ["z" if i == 0 else "q" for i in range(n)],  # one row: some folds never see it
            "y": y.astype(str),
        }
    )
    ctx = ToolContext.from_frame(df, target="y", task_type="binary")
    out = train_cv(ctx, TrainCVInput(family="lightgbm", spec=FeatureSpec(), folds=5))
    assert out.mean is not None and out.mean > 0.6
