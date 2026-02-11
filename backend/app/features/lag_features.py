"""Lagged demand covariates: Lag_1, Lag_7, Lag_30, Lag_90.

Assumes df is a single product's sales history, one row per day, sorted
ascending by date -- callers should group by product_id before calling this.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_LAGS = (1, 7, 30, 90)


def add_lag_features(
    df: pd.DataFrame,
    target_column: str = "quantity_sold",
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    df = df.sort_values("record_date").copy()
    for lag in lags:
        df[f"lag_{lag}"] = df[target_column].shift(lag)
    return df
