"""Automated data cleaning: null imputation, duplicate removal, outlier detection.

Mirrors the PRD's Stage 2 pipeline (Null Imputation -> Duplicate Removal ->
Outlier Detection via IQR/Z-score) and runs after column mapping, before rows
are validated and persisted.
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
    """Runs the full cleaning stage and returns the cleaned frame plus a report."""
    report = {"nulls_imputed": int(df.isna().sum().sum())}

    df = impute_nulls(df)
    df, duplicates_removed = drop_duplicates(df, key_columns)
    report["duplicates_removed"] = duplicates_removed

    outlier_mask = pd.Series(False, index=df.index)
    if "quantity_sold" in df.columns:
        outlier_mask |= flag_outliers_iqr(df["quantity_sold"])
    if "unit_price" in df.columns:
        outlier_mask |= flag_outliers_zscore(df["unit_price"])

    report["outliers_flagged"] = int(outlier_mask.sum())
    df = df.assign(_is_outlier=outlier_mask)

    return {"data": df, "report": report}
