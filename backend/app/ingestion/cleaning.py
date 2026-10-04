"""Turns an uploaded CSV plus a column mapping into rows ready to insert.

Parse -> reject unusable rows -> drop duplicate dates -> impute blank
numbers -> flag outliers.

Only rows that were in the file come out. Days missing from the file are
filled when history is loaded (app.ml.data_loading), not stored: a stored
placeholder would block a later upload of that day's real figures.

Outliers are reported but kept. They are usually the promotions and holidays
a forecast most needs to learn from, and dropping one would read as a day
with no sales at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from app.ingestion.column_mapper import CANONICAL_FIELDS

# tried in order; the one that parses the most rows wins, ties go to the earliest
DATE_FORMATS = (
    "ISO8601", "%m/%d/%Y", "%d/%m/%Y", "%m/%d/%y", "%d/%m/%y", "%Y/%m/%d",
    "%d-%m-%Y", "%d.%m.%Y", "%Y%m%d", "%d %b %Y", "%d-%b-%Y", "%b %d, %Y", "%d %B %Y", "%B %d, %Y",
)
EARLIEST_DATE = pd.Timestamp("2000-01-01")
MAX_QUANTITY = 2_147_483_647  # Integer column
MAX_PRICE = 99_999_999.99  # Numeric(10, 2)
MAX_REVENUE = 9_999_999_999.99  # Numeric(12, 2)

_TRUE = {"1", "1.0", "true", "t", "yes", "y", "on"}
_FALSE = {"0", "0.0", "false", "f", "no", "n", "off", ""}


@dataclass
class PreparedUpload:
    rows: pd.DataFrame
    rejected_count: int = 0
    rejected_reasons: list[str] = field(default_factory=list)
    duplicates_removed: int = 0
    outliers_flagged: int = 0
    warnings: list[str] = field(default_factory=list)


def _text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().fillna("")


def parse_dates(series: pd.Series) -> pd.Series:
    """One format for the whole column -- guessing per row would read
    03/04 as March and 13/04 as April in the same file."""
    text = _text(series)
    best = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce", utc=True).dt.tz_localize(None)
        if parsed.notna().sum() > best.notna().sum():
            best = parsed
    return best.dt.normalize()


def parse_numbers(series: pd.Series) -> pd.Series:
    """Numbers, tolerating currency symbols, thousands commas and percent signs."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        numbers = series.astype(float)
    else:
        text = _text(series).str.replace(r"[$€£%,\s]", "", regex=True)
        numbers = pd.to_numeric(text, errors="coerce").astype(float)
    return numbers.replace([np.inf, -np.inf], np.nan)


def parse_flags(series: pd.Series) -> tuple[pd.Series, int]:
    """(booleans, how many values weren't recognisable -- those read as False).

    bool() on the raw cell won't do: bool("no") is True."""
    text = _text(series).str.lower()
    unknown = ~text.isin(_TRUE | _FALSE)
    return text.isin(_TRUE).astype(bool), int(unknown.sum())


def flag_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def flag_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of values with |z-score| beyond the threshold."""
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(False, index=series.index)
    return ((series - series.mean()) / std).abs() > threshold


def prepare_upload(raw: pd.DataFrame, mapping: dict[str, str], today: date | None = None) -> PreparedUpload:
    """`mapping` is canonical field -> CSV column and must cover the required
    fields. Unmapped CSV columns are ignored."""
    df = pd.DataFrame({name: raw[mapping[name]] for name in CANONICAL_FIELDS if name in mapping})
    blank = df.apply(_text).eq("")
    result = PreparedUpload(rows=df)
    rejected = pd.Series(False, index=df.index)

    def reject(mask: pd.Series, reason: str) -> None:
        nonlocal rejected
        new = mask & ~rejected
        if new.any():
            result.rejected_reasons.append(f"{int(new.sum())} row(s) {reason}")
        rejected = rejected | new

    df["record_date"] = parse_dates(df["record_date"])
    df["quantity_sold"] = parse_numbers(df["quantity_sold"])
    df["unit_price"] = parse_numbers(df["unit_price"])

    reject(df["record_date"].isna(), "with a missing or unreadable date")
    reject(df["record_date"] > pd.Timestamp(today or date.today()), "dated in the future")
    reject(df["record_date"] < EARLIEST_DATE, f"dated before {EARLIEST_DATE.year}")
    for name, limit in (("quantity_sold", MAX_QUANTITY), ("unit_price", MAX_PRICE)):
        value = df[name]
        reject((value.isna() & ~blank[name]) | (value < 0) | (value > limit), f"with an invalid {name}")
    reject(df["quantity_sold"] * df["unit_price"] > MAX_REVENUE, "with an implausibly large revenue")

    df = df[~rejected].sort_values("record_date", kind="stable")
    before = len(df)
    df = df.drop_duplicates(subset="record_date", keep="first").reset_index(drop=True)
    result.rejected_count = int(rejected.sum())
    result.duplicates_removed = before - len(df)

    if df["quantity_sold"].isna().all() or df["unit_price"].isna().all():
        result.rejected_count += len(df)
        if len(df):
            result.rejected_reasons.append(f"{len(df)} row(s) with no usable quantity or price in the whole file")
        result.rows = df.iloc[0:0]
        return result

    for name in ("quantity_sold", "unit_price"):
        missing = int(df[name].isna().sum())
        if missing:
            result.warnings.append(f"{missing} blank {name} value(s) filled from the nearest earlier row")
            df[name] = df[name].ffill().bfill()
    df["quantity_sold"] = df["quantity_sold"].round().astype("int64")

    _normalise_optional(df, result)

    outliers = flag_outliers_iqr(df["quantity_sold"]) | flag_outliers_zscore(df["unit_price"])
    result.outliers_flagged = int(outliers.sum())
    if result.outliers_flagged:
        result.warnings.append(f"{result.outliers_flagged} row(s) look unusual for this file; kept, worth a check")

    result.rows = df
    return result


def _normalise_optional(df: pd.DataFrame, result: PreparedUpload) -> None:
    """Optional columns never cost a row: an unusable value becomes the default."""

    def warn(count: int, what: str) -> None:
        if count:
            result.warnings.append(f"{count} unreadable {what} value(s) ignored")

    for name in ("is_promotion", "is_holiday"):
        if name in df:
            df[name], unknown = parse_flags(df[name])
            warn(unknown, name)

    for name, low, high in (("discount_percentage", 0, 100), ("temperature_celsius", -90, 70)):
        if name in df:
            given = _text(df[name]) != ""
            value = parse_numbers(df[name])
            usable = value.between(low, high)
            warn(int((given & ~usable).sum()), name)
            df[name] = value.where(usable)

    if "weather_condition" in df:
        df["weather_condition"] = _text(df["weather_condition"]).str.lower().str.slice(0, 50)
