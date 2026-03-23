"""Automated data cleaning: null imputation, duplicate removal, outlier detection.

Mirrors the PRD's Stage 2 pipeline (Null Imputation -> Duplicate Removal ->
Outlier Detection via IQR/Z-score) and runs after column mapping, before rows
are validated and persisted. Also reindexes onto a gapless daily calendar --
see reindex_daily_calendar's docstring for why that has to happen here,
upstream of both training and app.ml.cross_validation.rolling_splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def impute_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Fills gaps with sane defaults rather than dropping rows outright.

    Numeric demand/price columns are forward-filled then median-filled;
    boolean flags default to False; free-text columns default to 'unknown'.
    """
    df = df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))

    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].fillna(False)

    object_cols = df.select_dtypes(include=["object"]).columns
    df[object_cols] = df[object_cols].fillna("unknown")

    return df


def reindex_daily_calendar(df: pd.DataFrame, date_column: str = "record_date") -> tuple[pd.DataFrame, int]:
    """Fills in any missing calendar days between the earliest and latest
    date present, so a downstream day t-1 lag/rolling feature
    (app.features) or CV fold cutoff (app.ml.cross_validation) is always
    actually yesterday -- not whichever day happened to have the previous
    row. A gap silently shifts every lag/rolling feature computed across it
    by however many days were missing, and a same-day-target CV split
    (positional, pre-2.1) or an uploaded CSV that just skips days a product
    was out of stock or unrecorded would otherwise never surface that.

    New rows get quantity_sold=0 -- a day with no record here means no sale
    was recorded that day, not "demand unknown" -- and NaN everywhere else,
    which impute_nulls (called right after this, in clean_sales_dataframe)
    forward-fills from the nearest real row.

    Returns (reindexed_df, rows_added). Only fills *between* the observed
    min and max date -- there's no basis for guessing what happened before
    the first or after the last row actually present.
    """
    if df.empty or date_column not in df.columns:
        return df, 0

    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])
    full_calendar = pd.date_range(df[date_column].min(), df[date_column].max(), freq="D")

    before = len(df)
    df = df.set_index(date_column).reindex(full_calendar)
    df.index.name = date_column

    if "quantity_sold" in df.columns:
        df["quantity_sold"] = df["quantity_sold"].fillna(0)

    df = df.reset_index()
    return df, len(df) - before


def drop_duplicates(df: pd.DataFrame, key_columns: list[str]) -> tuple[pd.DataFrame, int]:
    """Removes rows that duplicate an existing (product, date) key, keeping the first."""
    before = len(df)
    deduped = df.drop_duplicates(subset=key_columns, keep="first")
    return deduped, before - len(deduped)


def flag_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return (series < lower) | (series > upper)


def flag_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of values with |z-score| beyond the threshold."""
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(False, index=series.index)
    z = (series - series.mean()) / std
    return z.abs() > threshold


def clean_sales_dataframe(df: pd.DataFrame, key_columns: list[str]) -> dict:
    """Runs the full cleaning stage and returns the cleaned frame plus a report.

    Order matters: dedupe before reindexing (so a duplicate row for one date
    doesn't get counted as two different calendar days), reindex before
    imputation (so the gap-filled rows' NaN columns get the same ffill/
    median treatment as any other missing value), impute before outlier
    detection (so a transient NaN doesn't skew the IQR/Z-score thresholds).
    """
    df, duplicates_removed = drop_duplicates(df, key_columns)
    report = {"duplicates_removed": duplicates_removed}

    df, calendar_gaps_filled = reindex_daily_calendar(df)
    report["calendar_gaps_filled"] = calendar_gaps_filled

    report["nulls_imputed"] = int(df.isna().sum().sum())
    df = impute_nulls(df)

    outlier_mask = pd.Series(False, index=df.index)
    if "quantity_sold" in df.columns:
        outlier_mask |= flag_outliers_iqr(df["quantity_sold"])
    if "unit_price" in df.columns:
        outlier_mask |= flag_outliers_zscore(df["unit_price"])

    report["outliers_flagged"] = int(outlier_mask.sum())
    df = df.assign(_is_outlier=outlier_mask)

    return {"data": df, "report": report}
