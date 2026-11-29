"""Dataset loading: CSV / TSV / Parquet / Excel via polars, sha256, cleaning, schema inference, limits.

Cleaning (Phase 6, found on real data): every text cell is whitespace-stripped and NA-like tokens (blank,
" ", "N/A", "?", "-", ...) become missing; text columns that are really numbers (``$1,234.50``, ``(1,200)``,
``12.5%``, `` 42 ``) become Float64 and text dates in mixed formats become Datetime. Each conversion is
recorded
as a ``ColumnCoercion`` in ``DatasetMeta`` and replayed by ``clean_new_data`` when new rows are scored.

Inference rules for ``semantic_type`` (documented here so they are reviewable in one place):

- boolean dtype, or strings that are only yes/no/true/false/y/n/t/f/0/1 -> ``boolean``
- Date/Datetime dtype, or strings that are >= 95 % ISO-8601 dates (cast on load) -> ``datetime``
- numbers (and strings that mostly look like numbers but are not all numeric) are never guessed as
  ``categorical``: numeric dtype -> ``numeric``; numeric-looking strings -> ``unknown`` (mixed type)
- ``id_like``: >= 95 % unique values AND (an id-style name such as ``customer_id``, or a dense
  integer run like a row counter, or short non-free-text strings)
- remaining strings: free text (long / many words) -> ``text``, otherwise ``categorical``
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from dsagent.core.config import RunLimits, load_limits
from dsagent.core.state import (
    ColumnCoercion,
    ColumnMeta,
    DatasetMeta,
    RunWarning,
    SemanticType,
    TaskType,
)

logger = logging.getLogger("dsagent.core.loading")

CSV_SUFFIXES = {".csv", ".tsv", ".txt"}
PARQUET_SUFFIXES = {".parquet", ".pq"}
EXCEL_SUFFIXES = {".xlsx", ".xls", ".xlsm"}
SUPPORTED_SUFFIXES = CSV_SUFFIXES | PARQUET_SUFFIXES | EXCEL_SUFFIXES

MIN_ROWS_FOR_ID = 20
ID_UNIQUE_RATIO = 0.95
_ID_TOKENS = {"id", "uuid", "guid", "key", "idx", "index", "no", "number", "num", "ref"}
_BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
_ISO_DATE = r"^\s*\d{4}-\d{1,2}-\d{1,2}([T ]\d{1,2}:\d{2}(:\d{2})?(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?\s*$"


class LoadError(ValueError):
    """The upload cannot be used (unsupported type, too large, bad target...)."""


@dataclass
class LoadResult:
    df: pl.DataFrame
    dataset: DatasetMeta
    warnings: list[RunWarning]


# ---- small helpers -------------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def name_tokens(name: str) -> list[str]:
    """Split ``CustomerID`` / ``customer_id`` / ``customer-id`` into lowercase tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def name_is_idish(name: str) -> bool:
    toks = name_tokens(name)
    return bool(toks) and (toks[-1] in _ID_TOKENS or toks[0] in {"id", "uuid", "guid"})


def _is_numeric_dtype(dt: pl.DataType) -> bool:
    return dt.is_numeric()


def _is_stringy(dt: pl.DataType) -> bool:
    return dt in (pl.String, pl.Categorical) or isinstance(dt, (pl.Categorical, pl.Enum))


def numeric_like_fraction(s: pl.Series) -> float:
    """Share of non-null strings that parse as a number."""
    nn = s.drop_nulls()
    if nn.len() == 0:
        return 0.0
    parsed = nn.cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)
    return float(parsed.is_not_null().sum()) / nn.len()


# ---- cleaning text columns (Phase 6: real-data hardening) ------------------------------------------
# Cells that mean "no value" in exported spreadsheets. Compared after stripping whitespace, case-insensitive.
# ("none" is deliberately NOT here: it is a real category in many datasets, e.g. "no add-on".)
NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "#n/a", "nan", "null", "nil", "?", "-", "--", "missing", "(blank)"}
)
NUMERIC_STRING_SHARE = (
    0.95  # share of non-missing text values that must parse before a column becomes numeric
)
DATETIME_STRING_SHARE = 0.90
_THOUSANDS = r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$"
_LEADING_ZERO = r"^0\d"
# strptime formats tried for text dates (besides ISO); the day/month order of slash dates is chosen per column
_DATE_FORMATS_DM = ["%d/%m/%Y", "%d/%m/%y"]
_DATE_FORMATS_MD = ["%m/%d/%Y", "%m/%d/%y"]
_DATE_FORMATS_OTHER = [
    "%Y/%m/%d", "%d %b %Y", "%d-%b-%Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y", "%d.%m.%Y",
    "%Y%m%d", "%m/%d/%Y %H:%M", "%Y-%m-%d %H:%M:%S",
]  # fmt: skip


def normalize_na_tokens(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Strip surrounding whitespace from every text cell and turn NA-like tokens (blank, " ", "N/A", "?", ...)
    into real missing values. Returns the frame and ``{column: cells nulled}`` (only columns with any)."""
    counts: dict[str, int] = {}
    updates = []
    for name in df.columns:
        if df[name].dtype != pl.String:
            continue
        s = df[name].str.strip_chars()
        # quoted blanks such as ' ' or "" count too (OpenML's telco churn stores TotalCharges blanks as ' ')
        bare = s.str.strip_chars("'\"").str.strip_chars().str.to_lowercase()
        is_na = bare.is_in(list(NA_TOKENS)) & s.is_not_null()
        n = int(is_na.sum())
        if n:
            counts[name] = n
        updates.append(pl.when(is_na).then(None).otherwise(s).alias(name))
    return (df.with_columns(updates) if updates else df), counts


def parse_number_strings(s: pl.Series) -> pl.Series:
    """Text -> Float64 for numbers as spreadsheets write them: ``$1,234.50``, ``(1,200)`` (negative),
    ``12.5%`` (-> 0.125), `` 42 ``. Values that do not parse become null. Deterministic; also used when
    scoring new data."""
    name = s.name
    x = pl.col(name).cast(pl.String).str.strip_chars()
    neg = x.str.contains(r"^\(.*\)$") | x.str.contains(r"^-\s*[$€£¥]")
    body = x.str.replace_all(r"[()\s$€£¥]", "")
    pct = body.str.ends_with("%")
    body = body.str.strip_suffix("%")
    body = pl.when(body.str.contains(_THOUSANDS)).then(body.str.replace_all(",", "")).otherwise(body)
    v = body.cast(pl.Float64, strict=False)
    v = pl.when(neg & (v > 0)).then(-v).otherwise(v)
    v = pl.when(pct).then(v / 100.0).otherwise(v)
    return pl.DataFrame({name: s}).select(v.alias(name)).to_series()


def _parse_dates_with(s: pl.Series, formats: list[str]) -> pl.Series:
    """Coalesce ``str.to_datetime`` over ``formats`` in order (``"iso"`` = polars' own ISO parsing)."""
    x = s.cast(pl.String).str.strip_chars()
    out = pl.Series(s.name, [None] * len(s), dtype=pl.Datetime("us"))
    for f in formats:
        if f == "iso":
            got = x.str.to_datetime(strict=False, time_unit="us") if x.str.contains(_ISO_DATE).any() else None
        else:
            got = x.str.to_datetime(format=f, strict=False, time_unit="us")
        if got is not None:
            out = out.fill_null(got.cast(pl.Datetime("us")))
    return out


def _date_formats_for(nn: pl.Series) -> list[str] | None:
    """The format list that parses at least ``DATETIME_STRING_SHARE`` of ``nn`` (non-null text), or None."""
    if float(nn.str.contains(r"\d").mean() or 0.0) < 0.9 or float(nn.str.len_chars().mean() or 0) < 6:
        return None
    best: tuple[float, list[str]] | None = None
    for slash in (_DATE_FORMATS_MD, _DATE_FORMATS_DM):  # month-first wins ties (US exports)
        fmts = ["iso", *slash, *_DATE_FORMATS_OTHER]
        share = float(_parse_dates_with(nn, fmts).is_not_null().mean() or 0.0)
        if best is None or share > best[0]:
            best = (share, fmts)
    if best is None or best[0] < DATETIME_STRING_SHARE:
        return None
    return best[1]


def detect_coercions(df: pl.DataFrame) -> list[ColumnCoercion]:
    """Find text columns that are really numbers or dates. Text that only LOOKS numeric is left alone when it
    is probably a code (leading zeros such as ZIP codes, or an id-style name with all-unique values)."""
    out: list[ColumnCoercion] = []
    for name in df.columns:
        s = df[name]
        if s.dtype != pl.String:
            continue
        nn = s.drop_nulls()
        if nn.len() == 0:
            continue
        unique_ratio = nn.n_unique() / nn.len()
        nums = parse_number_strings(nn)
        n_ok = int(nums.is_not_null().sum())
        looks_coded = float(nn.str.contains(_LEADING_ZERO).mean() or 0.0) >= 0.05 or (
            name_is_idish(name) and unique_ratio >= ID_UNIQUE_RATIO
        )
        examples = [str(v) for v in nn.unique(maintain_order=True).head(3).to_list()]
        if n_ok / nn.len() >= NUMERIC_STRING_SHARE and not looks_coded:
            bad = nn.filter(nums.is_null()).unique(maintain_order=True).head(3).to_list()
            out.append(
                ColumnCoercion(
                    column=name,
                    kind="numeric",
                    n_converted=n_ok,
                    n_unparsed=nn.len() - n_ok,
                    examples=examples,
                    unparsed_examples=[str(v)[:20] for v in bad],
                )
            )
            continue
        if n_ok / nn.len() >= 0.5:  # mostly numbers: never a date
            continue
        fmts = _date_formats_for(nn)
        if fmts:
            n_dt = int(_parse_dates_with(nn, fmts).is_not_null().sum())
            out.append(
                ColumnCoercion(
                    column=name,
                    kind="datetime",
                    formats=fmts,
                    n_converted=n_dt,
                    n_unparsed=nn.len() - n_dt,
                    examples=examples,
                )  # fmt: skip
            )
    return out


def apply_coercions(df: pl.DataFrame, coercions: list[ColumnCoercion]) -> pl.DataFrame:
    """Convert columns exactly as recorded at upload. Columns that are already numeric / datetime are cast;
    absent columns are ignored (schema checks happen elsewhere)."""
    updates = []
    for c in coercions:
        if c.column not in df.columns:
            continue
        s = df[c.column]
        if c.kind == "numeric":
            updates.append(
                (s.cast(pl.Float64) if s.dtype.is_numeric() else parse_number_strings(s)).alias(c.column)
            )
        elif s.dtype == pl.String:
            updates.append(_parse_dates_with(s, c.formats).alias(c.column))
    return df.with_columns(updates) if updates else df


def clean_table(df: pl.DataFrame) -> tuple[pl.DataFrame, list[ColumnCoercion], dict[str, int]]:
    """NA tokens -> missing, then numbers-as-text and text dates -> real types. Returns
    ``(frame, coercions, na_counts)``; ``coercions`` replays the same conversion on new data."""
    df, na_counts = normalize_na_tokens(df)
    coercions = detect_coercions(df)
    return apply_coercions(df, coercions), coercions, na_counts


def clean_new_data(df: pl.DataFrame, coercions: list[ColumnCoercion]) -> pl.DataFrame:
    """The upload-time cleaning replayed on new rows (scoring): same NA tokens, same recorded conversions."""
    df, _ = normalize_na_tokens(df)
    df = apply_coercions(df, coercions)
    return _parse_iso_date_strings(df)


# ---- reading -------------------------------------------------------------------------------------
def read_table(path: str | Path) -> pl.DataFrame:
    """Read and clean CSV/TSV/Parquet/Excel into a polars DataFrame (no sampling, no limits)."""
    return read_table_with_coercions(path)[0]


def read_table_with_coercions(path: str | Path) -> tuple[pl.DataFrame, list[ColumnCoercion], dict[str, int]]:
    """``read_raw`` + ``clean_table``: the frame plus what was repaired (for DatasetMeta and warnings)."""
    df, coercions, na_counts = clean_table(read_raw(path))
    return _parse_iso_date_strings(df), coercions, na_counts


def read_raw(path: str | Path) -> pl.DataFrame:
    """Read CSV/TSV/Parquet/Excel as-is (no cleaning, no sampling, no limits)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in CSV_SUFFIXES:
        sep = "\t" if suf == ".tsv" else ","
        kw = {"separator": sep, "try_parse_dates": True, "encoding": "utf8-lossy"}
        try:
            df = pl.read_csv(p, infer_schema_length=10_000, **kw)
        except pl.exceptions.ComputeError:
            logger.info("CSV schema inference on 10k rows failed for %s; rescanning all rows", p.name)
            df = pl.read_csv(p, infer_schema_length=None, **kw)
    elif suf in PARQUET_SUFFIXES:
        df = pl.read_parquet(p)
    elif suf in EXCEL_SUFFIXES:
        df = pl.read_excel(p)
    else:
        raise LoadError(f"Unsupported file type {suf!r}. Supported: {sorted(SUPPORTED_SUFFIXES)}")
    return df


def _parse_iso_date_strings(df: pl.DataFrame) -> pl.DataFrame:
    """Cast string columns that are (nearly) all ISO-8601 dates to Datetime; leave others alone."""
    updates = []
    for name in df.columns:
        s = df[name]
        if s.dtype != pl.String:
            continue
        nn = s.drop_nulls()
        if nn.len() == 0:
            continue
        if float(nn.str.contains(_ISO_DATE).sum()) / nn.len() >= 0.95:
            updates.append(s.str.to_datetime(strict=False).alias(name))
    return df.with_columns(updates) if updates else df


# ---- schema inference ----------------------------------------------------------------------------
def _semantic_type(s: pl.Series) -> SemanticType:
    nn_series = s.drop_nulls()
    nn = nn_series.len()
    dt = s.dtype
    if dt == pl.Boolean:
        return "boolean"
    if dt in (pl.Date, pl.Datetime) or isinstance(dt, pl.Datetime):
        return "datetime"
    if nn == 0:
        return "unknown"
    n_unique = nn_series.n_unique()
    ratio = n_unique / nn
    idish = name_is_idish(s.name)

    if _is_numeric_dtype(dt):
        if nn >= MIN_ROWS_FOR_ID and ratio >= ID_UNIQUE_RATIO:
            integer_valued = dt.is_integer() or bool((nn_series % 1 == 0).all())
            if integer_valued:
                if idish:
                    return "id_like"
                lo, hi = nn_series.min(), nn_series.max()
                if lo is not None and hi is not None and (hi - lo + 1) <= 1.1 * nn:
                    return "id_like"  # dense integer run, e.g. a row counter
        return "numeric"

    if _is_stringy(dt):
        lowered = {str(v).strip().lower() for v in nn_series.unique().to_list()}
        if lowered <= _BOOL_TOKENS and len(lowered) <= 2:
            return "boolean"
        if numeric_like_fraction(s) >= 0.8:
            return "unknown"  # numbers stored as strings, or a mixed-type column
        lens = nn_series.cast(pl.String).str.len_chars()
        avg_len = float(lens.mean() or 0.0)
        avg_words = float(nn_series.cast(pl.String).str.count_matches(r"\s+").mean() or 0.0) + 1.0
        free_text = avg_words >= 3.0 or avg_len >= 40.0
        if nn >= MIN_ROWS_FOR_ID and ratio >= ID_UNIQUE_RATIO:
            if idish:
                return "id_like"
            return "text" if free_text else "id_like"
        if free_text and ratio >= 0.5:
            return "text"
        return "categorical"
    return "unknown"


def infer_column_meta(df: pl.DataFrame) -> list[ColumnMeta]:
    """Infer a ColumnMeta (dtype string, semantic type, missing, distinct) for every column."""
    out: list[ColumnMeta] = []
    for name in df.columns:
        s = df[name]
        out.append(
            ColumnMeta(
                name=name,
                dtype=str(s.dtype),
                semantic_type=_semantic_type(s),
                n_missing=int(s.null_count()),
                n_unique=int(s.drop_nulls().n_unique()),
            )
        )
    return out


def infer_task_type(s: pl.Series) -> tuple[TaskType | None, str, list[str]]:
    """Guess (task_type, confidence, reasons) for a candidate target column.

    Returns ``(None, "low", reasons)`` when the column cannot sensibly be a target.
    """
    nn = s.drop_nulls()
    n = nn.len()
    if n == 0:
        return None, "low", ["column is entirely missing"]
    k = nn.n_unique()
    dt = s.dtype
    if k < 2:
        return None, "low", ["only one distinct value; nothing to predict"]
    if dt == pl.Boolean or k == 2:
        return "binary", "high", [f"{k} distinct values"]
    if dt in (pl.Date, pl.Datetime) or isinstance(dt, pl.Datetime):
        return None, "low", ["datetime column cannot be a target directly"]
    if _is_stringy(dt):
        if k <= 50:
            return "multiclass", "high" if k <= 20 else "medium", [f"{k} string classes"]
        return None, "low", [f"{k} distinct string values; too many classes"]
    if dt.is_integer():
        ratio = k / n
        if k <= 20 and ratio < 0.05:
            conf = "high" if k <= 10 else "medium"
            return "multiclass", conf, [f"integer column with only {k} distinct values ({ratio:.2%} of rows)"]
        return "regression", "medium" if k <= 50 else "high", [f"integer column with {k} distinct values"]
    if dt.is_float():
        if bool((nn % 1 == 0).all()) and k <= 10:
            return "multiclass", "medium", [f"integer-valued floats with only {k} distinct values"]
        return "regression", "high", [f"continuous float column with {k} distinct values"]
    return None, "low", [f"unsupported dtype {dt}"]


# ---- sampling ------------------------------------------------------------------------------------
def sample_to_limit(
    df: pl.DataFrame, max_rows: int, seed: int, target: str | None = None, stratify: bool = False
) -> pl.DataFrame:
    """Seeded sample of at most ``max_rows`` rows (stratified on ``target`` if requested).

    Row order is preserved, so time-ordered data stays time-ordered.
    """
    n = df.height
    if n <= max_rows:
        return df
    rng = np.random.default_rng(seed)
    if stratify and target is not None and target in df.columns:
        grouped = df.with_row_index("__i").group_by(target, maintain_order=True).agg(pl.col("__i"))
        frac = max_rows / n
        picks = []
        for idx in grouped["__i"].to_list():
            k = min(len(idx), max(1, round(len(idx) * frac)))
            picks.append(rng.choice(np.asarray(idx), size=k, replace=False))
        chosen = np.concatenate(picks)
        if chosen.size > max_rows:
            chosen = rng.choice(chosen, size=max_rows, replace=False)
    else:
        chosen = rng.choice(n, size=max_rows, replace=False)
    return df[np.sort(chosen).tolist()]


# ---- public entry point --------------------------------------------------------------------------
def load_dataset(
    path: str | Path,
    *,
    limits: RunLimits | None = None,
    target: str | None = None,
    task_type: TaskType | None = None,
    time_column: str | None = None,
    dataset_id: str | None = None,
    seed: int | None = None,
) -> LoadResult:
    """Load a file, enforce limits, infer the schema and return ``(df, DatasetMeta, warnings)``.

    Above ``limits.data.max_rows`` the frame is sampled (seeded; stratified on a classification
    target when ``sample_strategy == "stratified"``) and a ``SAMPLED_ROWS`` warning is returned.
    """
    limits = limits or load_limits()
    seed = limits.seed if seed is None else seed
    p = Path(path)
    if not p.is_file():
        raise LoadError(f"File not found: {p.name}")
    if p.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise LoadError(f"Unsupported file type {p.suffix!r}. Supported: {sorted(SUPPORTED_SUFFIXES)}")
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > limits.data.max_upload_mb:
        raise LoadError(f"File is {size_mb:.0f} MB; limit is {limits.data.max_upload_mb} MB")

    digest = sha256_file(p)
    df, coercions, na_counts = read_table_with_coercions(p)
    if df.width == 0 or df.height == 0:
        raise LoadError("The file contains no data")
    if df.width > limits.data.max_columns:
        raise LoadError(f"{df.width} columns exceeds the limit of {limits.data.max_columns}")
    if len(set(df.columns)) != df.width:
        raise LoadError("Duplicate column names are not supported")
    for label, col in (("target", target), ("time column", time_column)):
        if col is not None and col not in df.columns:
            raise LoadError(f"{label} {col!r} is not a column of the dataset")

    warnings: list[RunWarning] = []
    if na_counts:
        cols = ", ".join(f"{c} ({n})" for c, n in sorted(na_counts.items(), key=lambda kv: -kv[1])[:8])
        warnings.append(
            RunWarning(
                code="NA_TOKENS_AS_MISSING",
                message=f"Blank / 'N/A' / '?'-style cells were treated as missing in: {cols}.",
                source="core.loading",
            )
        )
    for c in coercions:
        what = "numbers stored as text" if c.kind == "numeric" else "dates stored as text"
        warnings.append(
            RunWarning(
                code="COERCED_TEXT_COLUMN",
                message=(
                    f"Column '{c.column}' held {what} (e.g. {', '.join(repr(e) for e in c.examples)}); "
                    "converted "
                    f"{c.n_converted} values"
                    + (f", {c.n_unparsed} unreadable -> missing." if c.n_unparsed else ".")
                ),
                source="core.loading",
            )
        )
    n_original = df.height
    detected = task_type
    if target is not None and detected is None:
        detected = infer_task_type(df[target])[0]
    if n_original > limits.data.max_rows:
        stratify = limits.data.sample_strategy == "stratified" and detected in ("binary", "multiclass")
        df = sample_to_limit(df, limits.data.max_rows, seed, target, stratify)
        how = "stratified on the target" if stratify else "random"
        warnings.append(
            RunWarning(
                code="SAMPLED_ROWS",
                message=(
                    f"Dataset has {n_original} rows; sampled {df.height} ({how}, seed={seed}) "
                    f"to respect max_rows={limits.data.max_rows}."
                ),
                source="core.loading",
            )
        )
        logger.warning(warnings[-1].message)

    meta = DatasetMeta(
        dataset_id=dataset_id or digest[:12],
        filename=p.name,
        sha256=digest,
        n_rows_original=n_original,
        n_rows_used=df.height,
        n_cols=df.width,
        sampled=df.height < n_original,
        columns=infer_column_meta(df),
        target=target,
        task_type=detected if target is not None else None,
        time_column=time_column,
        coercions=coercions,
        na_tokens_replaced=na_counts,
    )
    return LoadResult(df=df, dataset=meta, warnings=warnings)
