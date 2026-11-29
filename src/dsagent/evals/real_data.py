"""Real-data benchmark set (Phase 6): public OpenML datasets, fetched on demand and cached under ``data/real/``.

Unlike ``data/benchmarks`` (synthetic, with planted problems), these are real tables with real mess: blank
strings, numbers stored as text, "?" markers, imbalanced targets and one well-known leak (``duration`` in the
bank-marketing data is only known after the call ends). ``messy_adult`` is adult with deliberately messy
encodings added (currency strings, thousands separators, blank strings, mixed date formats, a text customer id).

``data/real/`` is gitignored: run ``fetch_all()`` (or ``scripts/run_real_data.py``) to download. Fetching uses
``sklearn.datasets.fetch_openml`` (public, no login) and is the only network access in this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("dsagent.evals.real_data")

DEFAULT_DIR = Path("data") / "real"
OPENML_CACHE = Path(".cache") / "openml"


@dataclass(frozen=True)
class RealDataset:
    name: str
    openml_id: int | None  # None: derived from another dataset (see ``derived_from``)
    target: str
    task_type: str
    goal: str
    description: str
    derived_from: str | None = None

    @property
    def file(self) -> str:
        return f"{self.name}.csv"


REAL_DATASETS: dict[str, RealDataset] = {
    d.name: d
    for d in (
        RealDataset(
            "adult",
            1590,
            "class",
            "binary",
            "predict whether a person earns more than 50K a year and explain what drives it",
            "UCI Adult census income (48,842 rows, 14 features, '?' and blanks for missing).",
        ),
        RealDataset(
            "credit_g",
            31,
            "class",
            "binary",
            "predict which loan applicants are bad credit risks and explain why",
            "German credit (1,000 rows, 20 features); small data, noisy CV.",
        ),
        RealDataset(
            "bank_marketing",
            44234,
            "y",
            "binary",
            "predict which clients will subscribe to a term deposit after a marketing call",
            "UCI bank marketing (45,211 rows, 11.7% positives). 'duration' (call length) is only known after the "
            "call: a real-world leak.",
        ),
        RealDataset(
            "california_housing",
            43939,
            "median_house_value",
            "regression",
            "estimate the median house value of a district and explain what drives it",
            "California housing 1990 census (20,640 districts); total_bedrooms has missing values.",
        ),
        RealDataset(
            "telco_churn",
            42178,
            "Churn",
            "binary",
            "predict which customers will churn and what drives it",
            "IBM Telco customer churn (7,043 rows). TotalCharges is text with blank strings for new customers.",
        ),
        RealDataset(
            "messy_adult",
            None,
            "income",
            "binary",
            "predict whether a customer earns more than 50K a year and explain what drives it",
            "adult re-encoded the way spreadsheets arrive: a text customer id, '$1,234.00' currency strings, "
            "'12.5%' percentages, '1,234,567' thousands separators, blank and 'N/A' strings, and a sign-up date "
            "in three different formats.",
            derived_from="adult",
        ),
    )
}


def _fetch_openml(data_id: int) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    OPENML_CACHE.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=data_id, as_frame=True, data_home=str(OPENML_CACHE), parser="auto")
    return bunch.frame


def make_messy_adult(adult: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministically re-encode adult the way exported spreadsheets look. Same rows, same signal; only the
    encodings get worse (plus a text id and a sign-up date that carries no signal)."""
    rng = np.random.default_rng(seed)
    df = adult.copy()
    n = len(df)
    for c in df.columns:  # pandas categoricals -> plain strings, as a CSV round trip would give
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)

    ids = rng.choice(np.arange(100000, 999999), size=n, replace=False)
    df.insert(0, "customer_id", [f"CUST-{i:06d}" for i in ids])

    def blankify(values: list, share: float, tokens=("", " ", "N/A")) -> list:
        hit = rng.random(n) < share
        pick = rng.integers(0, len(tokens), n)
        return [tokens[pick[i]] if hit[i] else v for i, v in enumerate(values)]

    gain = df.pop("capital-gain").to_numpy()
    df["capital_gain_usd"] = blankify([f"${v:,.2f}" for v in gain], 0.02)
    loss = df.pop("capital-loss").to_numpy()
    df["capital_loss_usd"] = [f"(${v:,.0f})" if v else "$0" for v in loss]  # accounting negatives
    fnl = df.pop("fnlwgt").to_numpy()
    df["census_weight"] = [f"{v:,}" for v in fnl]
    hours = df.pop("hours-per-week").to_numpy()
    df["work_time_pct"] = blankify([f"{100 * v / 40:.1f}%" for v in hours], 0.01)  # share of a 40-hour week
    df["occupation"] = blankify(df["occupation"].tolist(), 0.03, ("", " ", "?"))

    days = rng.integers(0, 3 * 365, n)
    base = np.datetime64("2021-01-01")
    fmt = rng.integers(0, 3, n)
    dates = []
    for d, f in zip(days, fmt, strict=True):
        ts = pd.Timestamp(base + np.timedelta64(int(d), "D"))
        dates.append(ts.strftime(("%Y-%m-%d", "%m/%d/%Y", "%d %b %Y")[f]))
    df["signup_date"] = dates
    df = df.rename(columns={"class": "income"})
    return df


def fetch(name: str, data_dir: str | Path = DEFAULT_DIR, *, force: bool = False) -> Path:
    """Download (once) and write ``<data_dir>/<name>.csv``. Returns the path."""
    ds = REAL_DATASETS[name]
    out = Path(data_dir) / ds.file
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    if ds.derived_from:
        src = REAL_DATASETS[ds.derived_from]
        assert src.openml_id is not None
        frame = make_messy_adult(_fetch_openml(src.openml_id))
    else:
        assert ds.openml_id is not None
        frame = _fetch_openml(ds.openml_id)
    frame.to_csv(out, index=False)
    logger.info("wrote %s (%d rows, %d columns)", out, len(frame), frame.shape[1])
    return out


def fetch_all(data_dir: str | Path = DEFAULT_DIR, *, force: bool = False) -> dict[str, Path]:
    return {name: fetch(name, data_dir, force=force) for name in REAL_DATASETS}
