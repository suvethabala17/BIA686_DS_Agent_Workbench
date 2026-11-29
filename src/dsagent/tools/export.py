"""``export_pipeline_code``: turn the final FeatureSpec + model + params into a runnable ``pipeline.py``.

The generated script uses only pandas, numpy and scikit-learn (plus LightGBM or XGBoost when that family was
chosen). It does not import ``dsagent``. It recreates, from the raw file, the same train/held-out split
(``train_test_split`` with the recorded seed, stratified for classification), the same seeded folds and the
same feature steps, then cross-validates the chosen model on the train split and prints the score next to the
one recorded in the run. The held-out rows are only scored when the script is started with ``--holdout``.

Everything in the script is decided here, deterministically, from the run's recorded configuration; no LLM
writes any of it. Known limits (also stated in the script header): a run that sampled rows above
``max_rows`` split a sample, not the whole file, so such a run will not reproduce exactly.
"""

from __future__ import annotations

import importlib.metadata as md
import logging
import pprint
import sys
from typing import Any

from pydantic import Field

from dsagent.core.context import ToolContext
from dsagent.core.loading import NA_TOKENS
from dsagent.core.outputs import ToolInput, ToolOutput, tool
from dsagent.core.state import ColumnCoercion, ColumnMeta, TaskType
from dsagent.tools.common import encode_target
from dsagent.tools.features import FALSE_TOKENS, TRUE_TOKENS, FeatureSpec, _resolve
from dsagent.tools.modeling import Family, ParamValue, _build_estimator, default_primary_metric

logger = logging.getLogger("dsagent.tools.export")

EXPORT_DIR = "export"

_TEMPLATE = '''#!/usr/bin/env python
"""Reproducible pipeline exported by BIA686 DS Agent Workbench.

Run:       @@RUN_ID@@
Goal:      @@GOAL@@
Target:    @@TARGET@@ (@@TASK@@)       Metric: @@METRIC@@
Model:     @@FAMILY@@ @@PARAMS_COMMENT@@
Features:  spec @@SPEC_ID@@ reads @@N_INPUTS@@ raw columns
Excluded:  @@EXCLUDED_COMMENT@@
Recorded:  @@RECORDED_COMMENT@@

Usage:
    pip install -r requirements.txt
    python pipeline.py --data @@DATA_FILE@@            # cross-validate on the train split
    python pipeline.py --data @@DATA_FILE@@ --holdout # also score the held-out split (once, to reproduce)

What it does, in order: read the file; drop rows with a missing target; recreate the same train/held-out
split (seed @@SEED@@, @@SPLIT_COMMENT@@); build the feature pipeline; cross-validate the model on the TRAIN
split only; print mean +/- std of the metric. Every fitted step (imputer, scaler, encoder) is refit inside each
fold, so nothing leaks across folds. Limits: if the original run sampled rows (more than 100,000), it split a
sample and this script will not match exactly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder
@@MODEL_IMPORT@@

# ----------------------------------------------------------------------------------------------------------
# Configuration recorded by the workbench
# ----------------------------------------------------------------------------------------------------------
SEED = @@SEED@@
TARGET = @@TARGET_LIT@@
TASK = @@TASK_LIT@@  # binary | multiclass | regression
METRIC = @@METRIC_LIT@@
CV_FOLDS = @@FOLDS@@
TEST_SIZE = @@TEST_SIZE@@
STRATIFY = @@STRATIFY@@
TIME_COLUMN = @@TIME_LIT@@
RECORDED_CV_MEAN = @@REC_MEAN@@
RECORDED_CV_STD = @@REC_STD@@

# Raw columns the feature pipeline reads, and how each one is typed (numeric/boolean -> float, datetime,
# anything else -> text). Columns that are not listed here (excluded or unused) are never read.
INPUT_COLUMNS = @@INPUT_COLUMNS@@
COLUMN_TYPES = @@COLUMN_TYPES@@

# Cleaning the workbench applied at upload: text cells are stripped, these tokens mean "missing", and the
# columns in COERCIONS held numbers / dates stored as text ("$1,234.50", "(1,200)", "12.5%", mixed date formats).
NA_TOKENS = @@NA_TOKENS@@
TRUE_TOKENS = @@TRUE_TOKENS@@
FALSE_TOKENS = @@FALSE_TOKENS@@
COERCIONS = @@COERCIONS@@  # column -> ("numeric", []) or ("datetime", [formats tried in order; "iso" = ISO 8601])
EXCLUDED_COLUMNS = @@EXCLUDED_LIT@@  # dropped by the audit; shown here for the record

# Feature steps (all fitted steps live inside the sklearn pipeline below)
DERIVE = @@DERIVE@@
NUMERIC_GROUPS = @@NUMERIC_GROUPS@@  # (impute strategy, fill value, scaler, columns)
ONEHOT_GROUPS = @@ONEHOT_GROUPS@@  # (max categories, columns)
TARGET_ENCODE_GROUPS = @@TE_GROUPS@@  # (smoothing, columns)

SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


class DerivedColumns(BaseEstimator, TransformerMixin):
    """Stateless step: ratios, interactions, log, datetime parts, then drops. Learns nothing from data."""

    def __init__(self, log=(), ratios=(), interactions=(), datetime_parts=(), drop=()):
        self.log = log
        self.ratios = ratios
        self.interactions = interactions
        self.datetime_parts = datetime_parts
        self.drop = drop

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for new, num, den in self.ratios:  # numerator / denominator, NaN where the denominator is 0
            n, d = X[num].to_numpy(dtype=float), X[den].to_numpy(dtype=float)
            r = np.full(len(X), np.nan)
            np.divide(n, d, out=r, where=(d != 0) & np.isfinite(d))
            r[~np.isfinite(r)] = np.nan
            X[new] = r
        for new, cols in self.interactions:  # product of columns
            prod = np.ones(len(X))
            for c in cols:
                prod = prod * X[c].to_numpy(dtype=float)
            X[new] = prod
        for c in self.log:  # log1p(max(x, 0)), in place
            X[c] = np.log1p(np.clip(X[c].to_numpy(dtype=float), 0.0, None))
        for col, parts in self.datetime_parts:
            ts = pd.to_datetime(X[col], errors="coerce")
            for p in parts:
                attr = {"dayofweek": "day_of_week", "dayofyear": "day_of_year"}.get(p, p)
                X[f"{col}_{p}"] = np.asarray(getattr(ts.dt, attr), dtype=float)
            X = X.drop(columns=[col])
        return X.drop(columns=list(self.drop), errors="ignore")


def build_features() -> Pipeline:
    """The feature pipeline: derived columns, then impute / scale / one-hot / target-encode by column group."""
    transformers = []
    for i, (strategy, fill, scaler, cols) in enumerate(NUMERIC_GROUPS):
        steps = [
            (
                "impute",
                SimpleImputer(
                    strategy=strategy, fill_value=fill if strategy == "constant" else None, keep_empty_features=True
                ),
            )
        ]
        if scaler:
            steps.append(("scale", SCALERS[scaler]()))
        transformers.append((f"num{i}", Pipeline(steps), cols))
    for k, cols in ONEHOT_GROUPS:
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=k, sparse_output=False)
        transformers.append((f"onehot{k}", Pipeline([("onehot", enc)]), cols))
    for i, (smooth, cols) in enumerate(TARGET_ENCODE_GROUPS):
        enc = TargetEncoder(smooth=smooth, cv=KFold(5, shuffle=True, random_state=SEED))
        transformers.append((f"target_enc{i}", Pipeline([("target_encode", enc)]), cols))
    columns = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("derive", DerivedColumns(**DERIVE)), ("columns", columns)])


def build_model():
    """The chosen model and its hyperparameters (CPU only, 2 threads)."""
    return @@MODEL_CALL@@


# ----------------------------------------------------------------------------------------------------------
# Data and split
# ----------------------------------------------------------------------------------------------------------
def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    if suffix in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(p)
    sep = "\\t" if suffix == ".tsv" else ","
    return pd.read_csv(p, sep=sep, keep_default_na=False, na_values=[""])  # only empty cells are missing


def parse_numbers(s: pd.Series) -> pd.Series:
    """'$1,234.50' -> 1234.5, '(1,200)' -> -1200, '12.5%' -> 0.125; anything else -> NaN."""
    t = s.astype("string").str.strip()
    neg = (t.str.match(r"^\\(.*\\)$") | t.str.match(r"^-\\s*[$€£¥]")).fillna(False).astype(bool)
    body = t.str.replace(r"[()\\s$€£¥]", "", regex=True)
    pct = body.str.endswith("%").fillna(False).astype(bool)
    body = body.str.replace(r"%$", "", regex=True)
    thousands = body.str.match(r"^[-+]?\\d{1,3}(,\\d{3})+(\\.\\d+)?$").fillna(False).astype(bool)
    body = body.where(~thousands, body.str.replace(",", "", regex=False))
    v = pd.to_numeric(body, errors="coerce").astype(float)
    v = v.where(~(neg & (v > 0)), -v)
    return v.where(~pct, v / 100.0)


def parse_dates(s: pd.Series, formats) -> pd.Series:
    t = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[us]")
    for f in formats:
        got = pd.to_datetime(t, errors="coerce", format="ISO8601" if f == "iso" else f)
        out = out.fillna(got.astype("datetime64[us]"))
    return out


def is_text(s: pd.Series) -> bool:
    """Text column: object dtype (pandas 2) or the string dtype (pandas 3 reads text as ``str``)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s.dtype)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Strip text cells, turn NA tokens into missing values, then apply the recorded conversions."""
    df = df.copy()
    for name in df.columns:
        if is_text(df[name]):
            t = df[name].astype("string").str.strip()
            m = t.mask(t.str.lower().isin(NA_TOKENS))
            df[name] = m.astype(object).where(m.notna(), np.nan)
    for name, (kind, formats) in COERCIONS.items():
        if name in df.columns:
            df[name] = parse_numbers(df[name]) if kind == "numeric" else parse_dates(df[name], formats)
    return df


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Type each input column the way the workbench did (``df`` already went through ``clean_frame``)."""
    data = {}
    for name in INPUT_COLUMNS:
        kind, s = COLUMN_TYPES[name], df[name]
        if kind == "datetime":
            data[name] = pd.to_datetime(s, errors="coerce")
        elif kind == "boolean" and is_text(s):  # yes/no, true/false, y/n, 1/0 text
            low = s.astype("string").str.strip().str.lower()
            data[name] = np.where(low.isin(TRUE_TOKENS), 1.0, np.where(low.isin(FALSE_TOKENS), 0.0, np.nan))
        elif kind in ("numeric", "boolean"):
            data[name] = pd.to_numeric(s.astype(float) if s.dtype == bool else s, errors="coerce").astype(float)
        else:
            data[name] = s.where(s.isna(), s.astype(str)).astype(object)
    return pd.DataFrame(data, index=df.index)


def encode_target(y_raw: pd.Series):
    if TASK in ("binary", "multiclass"):
        labels = y_raw.astype(str).to_numpy()
        classes, codes = np.unique(labels, return_inverse=True)
        return codes.astype(int), [str(c) for c in classes]
    return y_raw.astype(float).to_numpy(), None


def time_order_of(df: pd.DataFrame) -> np.ndarray:
    ts = pd.to_datetime(df[TIME_COLUMN], errors="coerce").fillna(pd.Timestamp.min)
    return np.argsort(ts.to_numpy(), kind="stable")  # missing times first, like the workbench


def split_rows(df: pd.DataFrame):
    """(train_positions, test_positions) into ``df`` (rows with a missing target already removed)."""
    n = len(df)
    if TIME_COLUMN:
        order = time_order_of(df)
        n_test = max(1, int(round(n * TEST_SIZE)))
        return order[: n - n_test], order[n - n_test :]
    idx = np.arange(n)
    if TASK in ("binary", "multiclass") and STRATIFY:
        try:
            tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=df[TARGET].astype(str).to_numpy())
            return np.sort(tr), np.sort(te)
        except ValueError:
            pass  # a class too small to stratify: the workbench fell back to a random split too
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)
    return np.sort(tr), np.sort(te)


def cv_folds(y: np.ndarray, train_df: pd.DataFrame):
    if TIME_COLUMN:
        order = time_order_of(train_df)
        return [(np.sort(order[a]), np.sort(order[b])) for a, b in TimeSeriesSplit(n_splits=CV_FOLDS).split(order)]
    if TASK in ("binary", "multiclass") and np.bincount(y).min() >= 2:
        k = min(CV_FOLDS, int(np.bincount(y).min()))
        return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    return list(KFold(CV_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y))))


# ----------------------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------------------
def predict(model, X):
    """(hard label or None, probabilities or values)."""
    if TASK == "regression":
        return None, np.asarray(model.predict(X), dtype=float)
    proba = np.asarray(model.predict_proba(X), dtype=float)
    proba = proba / proba.sum(axis=1, keepdims=True)
    return proba.argmax(axis=1), proba


def score(y, label, pv, n_classes: int) -> float:
    pos = pv[:, 1] if TASK == "binary" and pv.ndim == 2 else pv
    if METRIC == "roc_auc":
        return skm.roc_auc_score(y, pos)
    if METRIC == "pr_auc":
        return skm.average_precision_score(y, pos)
    if METRIC == "f1":
        return skm.f1_score(y, label)
    if METRIC == "macro_f1":
        return skm.f1_score(y, label, average="macro")
    if METRIC == "accuracy":
        return skm.accuracy_score(y, label)
    if METRIC == "log_loss":
        return skm.log_loss(y, pv if pv.ndim == 2 else np.column_stack([1 - pv, pv]), labels=list(range(n_classes)))
    if METRIC == "rmse":
        return float(np.sqrt(skm.mean_squared_error(y, pv)))
    if METRIC == "mae":
        return skm.mean_absolute_error(y, pv)
    if METRIC == "r2":
        return skm.r2_score(y, pv)
    raise ValueError(f"unknown metric {METRIC!r}")


def mean_std(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0) if a.size else (float("nan"), float("nan"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce the workbench's cross-validated score.")
    ap.add_argument("--data", required=True, help="the original data file (CSV, TSV, Parquet or Excel)")
    ap.add_argument("--holdout", action="store_true", help="also score the held-out split (once)")
    args = ap.parse_args()

    df = clean_frame(read_table(args.data))
    df = df[df[TARGET].notna()].reset_index(drop=True)
    train_pos, test_pos = split_rows(df)
    train_df, test_df = df.iloc[train_pos].reset_index(drop=True), df.iloc[test_pos].reset_index(drop=True)
    X, (y, classes) = to_model_frame(train_df), encode_target(train_df[TARGET])
    k = len(classes) if classes else 0
    print(f"rows: {len(df)} ({len(train_df)} train / {len(test_df)} held out); target {TARGET!r} ({TASK})")

    pipe, est = build_features(), build_model()
    scores = []
    for i, (tr, te) in enumerate(cv_folds(y, train_df)):
        if k and len(np.unique(y[tr])) < k:
            print(f"fold {i}: training rows miss a class; skipped")
            continue
        p, m = clone(pipe), clone(est)
        Xt_tr = p.fit_transform(X.iloc[tr], y[tr])
        m.fit(Xt_tr, y[tr])
        label, pv = predict(m, p.transform(X.iloc[te]))
        scores.append(score(y[te], label, pv, k))
        print(f"fold {i}: {METRIC} = {scores[-1]:.4f}")
    mean, std = mean_std(scores)
    print(f"CV {METRIC}: {mean:.4f} +/- {std:.4f} over {len(scores)} folds (train split only)")
    if RECORDED_CV_MEAN is not None:
        print(f"recorded in the workbench: {RECORDED_CV_MEAN:.4f} +/- {RECORDED_CV_STD or 0.0:.4f}")

    if args.holdout:
        p, m = clone(pipe), clone(est)
        m.fit(p.fit_transform(X, y), y)
        Xte = to_model_frame(test_df)
        if classes is not None:
            lookup = {c: i for i, c in enumerate(classes)}
            yte = np.array([lookup[str(v)] for v in test_df[TARGET]], dtype=int)
        else:
            yte = test_df[TARGET].astype(float).to_numpy()
        label, pv = predict(m, p.transform(Xte))
        print(f"held-out {METRIC}: {score(yte, label, pv, k):.4f} on {len(test_df)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def _lit(value: Any, indent: int = 0) -> str:
    """A readable Python literal for plain data (str/num/None/list/tuple/dict)."""
    text = pprint.pformat(value, width=100 - indent, sort_dicts=False, compact=True)
    pad = " " * indent
    return text.replace("\n", "\n" + pad)


def _model_source(est: Any) -> tuple[str, str]:
    """(import line, constructor call) for a fitted-nothing estimator, listing only non-default settings."""
    cls = type(est)
    default = cls().get_params()
    kwargs = {k: v for k, v in est.get_params().items() if k not in default or default[k] != v}
    root = cls.__module__.split(".")[0]
    module = root if root in ("lightgbm", "xgboost") else ".".join(cls.__module__.split(".")[:2])
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    return f"from {module} import {cls.__name__}", f"{cls.__name__}({args})"


def _versions(family: str) -> str:
    pkgs = ["numpy", "pandas", "scikit-learn"] + (
        {"lightgbm": ["lightgbm"], "xgboost": ["xgboost"]}.get(family, [])
    )
    lines = ["# Versions the workbench ran with. Python " + ".".join(map(str, sys.version_info[:3]))]
    for name in pkgs:
        try:
            lines.append(f"{name}=={md.version(name)}")
        except md.PackageNotFoundError:
            lines.append(name)
    return "\n".join(lines) + "\n"


def generate_pipeline_code(
    *,
    family: str,
    params: dict[str, Any],
    spec: FeatureSpec,
    columns: list[ColumnMeta],
    target: str,
    task_type: TaskType,
    metric: str,
    seed: int,
    folds: int,
    test_size: float,
    stratify: bool,
    n_jobs: int,
    time_column: str | None = None,
    recorded_cv_mean: float | None = None,
    recorded_cv_std: float | None = None,
    excluded_columns: list[str] | None = None,
    run_id: str = "",
    goal: str = "",
    data_file: str = "data.csv",
    split_strategy: str | None = None,
    coercions: list[ColumnCoercion] | None = None,
) -> tuple[str, str]:
    """``(pipeline.py text, requirements.txt text)``. Pure: nothing is fitted, nothing is read from disk.

    Raises ``ValueError`` for the dummy baseline or an unknown family, and ``FeatureSpecError`` when the spec
    does not fit the columns."""
    if family == "dummy":
        raise ValueError("The dummy baseline is not exported.")
    res = _resolve(spec, columns, target, scale_numeric=(family == "linear"))
    est = _build_estimator(family, params, task_type, seed, n_jobs)
    model_import, model_call = _model_source(est)
    meta = {c.name: c.semantic_type for c in columns}
    kinds = {n: (meta[n] if meta[n] in ("datetime", "numeric", "boolean") else "text")
             for n in res.input_columns}  # fmt: skip
    if time_column and time_column not in kinds:
        kinds[time_column] = "datetime"
    groups: dict[tuple, list[str]] = {}
    for col, strat, fill, scaler in res.numeric:
        groups.setdefault((strat, fill, scaler), []).append(col)
    numeric_groups = [(s, f, sc, cols) for (s, f, sc), cols in groups.items()]
    by_k: dict[int, list[str]] = {}
    for col, k in res.onehot:
        by_k.setdefault(k, []).append(col)
    by_s: dict[Any, list[str]] = {}
    for col, smooth in res.target_encoded:
        by_s.setdefault(smooth, []).append(col)
    d = res.derive
    derive = {
        "log": tuple(d.log),
        "ratios": tuple(d.ratios),
        "interactions": tuple(d.interactions),
        "datetime_parts": tuple(d.datetime_parts),
        "drop": tuple(d.drop),
    }
    excluded = list(excluded_columns or [])
    strategy = split_strategy or (
        "time-ordered, last share is held out" if time_column
        else "stratified" if task_type != "regression" and stratify else "random"
    )  # fmt: skip
    rec = (
        f"CV {metric} {recorded_cv_mean:.4f} +/- {recorded_cv_std or 0.0:.4f}" if recorded_cv_mean is not None
        else "(no recorded score)"
    )  # fmt: skip
    input_cols = list(res.input_columns)
    all_kinds = {**kinds, **({time_column: "datetime"} if time_column else {})}
    subs = {
        "RUN_ID": run_id or "(unknown)",
        "GOAL": goal.replace("\n", " ")[:200] or "(not recorded)",
        "TARGET": target,
        "TASK": task_type,
        "METRIC": metric,
        "FAMILY": family,
        "PARAMS_COMMENT": f"with {params}" if params else "with default hyperparameters",
        "SPEC_ID": spec.spec_id,
        "N_INPUTS": str(len(input_cols)),
        "EXCLUDED_COMMENT": ", ".join(excluded) if excluded else "none",
        "RECORDED_COMMENT": rec,
        "DATA_FILE": data_file,
        "SEED": str(seed),
        "SPLIT_COMMENT": strategy,
        "MODEL_IMPORT": model_import,
        "TARGET_LIT": repr(target),
        "TASK_LIT": repr(task_type),
        "METRIC_LIT": repr(metric),
        "FOLDS": str(folds),
        "TEST_SIZE": repr(test_size),
        "STRATIFY": repr(bool(stratify)),
        "TIME_LIT": repr(time_column),
        "REC_MEAN": repr(None if recorded_cv_mean is None else round(float(recorded_cv_mean), 6)),
        "REC_STD": repr(None if recorded_cv_std is None else round(float(recorded_cv_std), 6)),
        "INPUT_COLUMNS": _lit(input_cols, 0),
        "COLUMN_TYPES": _lit(
            {n: all_kinds[n] for n in dict.fromkeys([*input_cols, *([time_column] if time_column else [])])},
            0,
        ),
        "EXCLUDED_LIT": _lit(excluded, 0),
        "DERIVE": _lit(derive, 0),
        "NUMERIC_GROUPS": _lit(numeric_groups, 0),
        "ONEHOT_GROUPS": _lit(list(by_k.items()), 0),
        "TE_GROUPS": _lit(list(by_s.items()), 0),
        "MODEL_CALL": model_call,
        "NA_TOKENS": _lit(sorted(NA_TOKENS), 0),
        "TRUE_TOKENS": _lit(sorted(TRUE_TOKENS), 0),
        "FALSE_TOKENS": _lit(sorted(FALSE_TOKENS), 0),
        "COERCIONS": _lit({c.column: (c.kind, list(c.formats)) for c in (coercions or [])}, 0),
    }
    code = _TEMPLATE
    for key, val in subs.items():
        code = code.replace(f"@@{key}@@", val)
    if "@@" in code:
        raise RuntimeError("unfilled placeholder in the pipeline template")
    return code, _versions(family)


def pipeline_from_state(state: Any) -> tuple[str, str] | None:
    """``(pipeline.py, requirements.txt)`` from a saved ``RunState`` alone (no data, no fitted model), or ``None``
    when the run has no selected model or feature spec yet. This is what lets the dashboard offer the code for a
    run that finished before the export tool existed."""
    exp = next((e for e in state.experiments if e.selected), None)
    ds = state.dataset
    if (
        exp is None
        or state.feature_spec is None
        or exp.model_family == "dummy"
        or not ds.target
        or not ds.task_type
    ):
        return None
    metric = exp.cv.get("metric")
    if metric is None:
        return None
    return generate_pipeline_code(
        family=exp.model_family,
        params=dict(exp.params),
        spec=FeatureSpec.model_validate(state.feature_spec),
        columns=list(ds.columns),
        target=ds.target,
        task_type=ds.task_type,
        metric=metric,
        seed=state.limits.seed,
        folds=state.limits.split.cv_folds,
        test_size=state.limits.split.test_size,
        stratify=state.limits.split.stratify,
        n_jobs=state.limits.compute.n_jobs,
        time_column=ds.time_column,
        recorded_cv_mean=exp.metrics.get(metric),
        recorded_cv_std=exp.metrics_std.get(metric),
        excluded_columns=state.excluded_columns(),
        run_id=state.run_id,
        goal=state.goal.text,
        data_file=ds.filename,
        split_strategy=ds.split.strategy if ds.split else None,
        coercions=ds.coercions,
    )


# ---- the tool -----------------------------------------------------------------------------------------
class ExportPipelineInput(ToolInput):
    family: Family
    params: dict[str, ParamValue] = Field(default_factory=dict)
    spec: FeatureSpec = Field(default_factory=FeatureSpec)
    metric: str | None = Field(None, description="Default: the metric of the run's experiments.")
    recorded_cv_mean: float | None = Field(None, description="Printed next to the reproduced score.")
    recorded_cv_std: float | None = None
    excluded_columns: list[str] = Field(default_factory=list, description="For the script header only.")
    data_file: str | None = Field(None, description="File name shown in the usage line.")


class ExportPipelineOutput(ToolOutput):
    family: str
    spec_id: str
    metric: str
    n_input_columns: int
    input_columns: list[str]
    excluded_columns: list[str]
    files: list[str]  # relative to the run folder; empty when the context has no run
    command: str
    pipeline_py: str
    requirements_txt: str


@tool()
def export_pipeline_code(ctx: ToolContext, inp: ExportPipelineInput) -> ExportPipelineOutput:
    """Generate a runnable, reproducible ``pipeline.py`` (pandas + scikit-learn / LightGBM / XGBoost) and a
    ``requirements.txt`` from the final FeatureSpec, excluded columns, model family and hyperparameters.

    The script recreates the split and folds from the recorded seed and prints its cross-validated score next
    to the recorded one. With a persisted run the files are written to ``runs/<id>/export/``.
    """
    ctx.require_train("export_pipeline_code")
    target = ctx.resolve_target()
    if ctx.task_type is None:
        raise ValueError("Task type is unknown.")
    state = ctx.state
    metric = inp.metric or (state.goal.metric if state is not None else None)
    if metric is None and state is not None and state.experiments:
        metric = state.experiments[0].cv.get("metric")
    if metric is None:
        metric = default_primary_metric(ctx.task_type, encode_target(ctx, target)[0])
    data_file = inp.data_file or (state.dataset.filename if state is not None else "data.csv")
    code, reqs = generate_pipeline_code(
        family=inp.family,
        params=dict(inp.params),
        spec=inp.spec,
        columns=ctx.columns,
        target=target,
        task_type=ctx.task_type,
        metric=metric,
        seed=ctx.seed,
        folds=ctx.limits.split.cv_folds,
        test_size=ctx.limits.split.test_size,
        stratify=ctx.limits.split.stratify,
        n_jobs=ctx.n_jobs,
        time_column=ctx.time_column,
        recorded_cv_mean=inp.recorded_cv_mean,
        recorded_cv_std=inp.recorded_cv_std,
        excluded_columns=inp.excluded_columns,
        run_id=state.run_id if state is not None else "",
        goal=state.goal.text if state is not None else "",
        data_file=data_file,
        split_strategy=(state.dataset.split.strategy if state is not None and state.dataset.split else None),
        coercions=(state.dataset.coercions if state is not None else None),
    )
    files: list[str] = []
    if ctx.paths is not None:
        out = ctx.paths.dir / EXPORT_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / "pipeline.py").write_bytes(code.encode("utf-8"))  # bytes: keep LF on Windows too
        (out / "requirements.txt").write_bytes(reqs.encode("utf-8"))
        files = [f"{EXPORT_DIR}/pipeline.py", f"{EXPORT_DIR}/requirements.txt"]
    res = _resolve(inp.spec, ctx.columns, target, scale_numeric=(inp.family == "linear"))
    return ExportPipelineOutput(
        summary=f"Generated pipeline.py for {inp.family} on spec {inp.spec.spec_id}: reads "
        f"{len(res.input_columns)} columns, {len(inp.excluded_columns)} excluded.",
        family=inp.family,
        spec_id=inp.spec.spec_id,
        metric=metric,
        n_input_columns=len(res.input_columns),
        input_columns=list(res.input_columns),
        excluded_columns=list(inp.excluded_columns),
        files=files,
        command=f"python pipeline.py --data {data_file}",
        pipeline_py=code,
        requirements_txt=reqs,
    )
