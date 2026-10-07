"""Rolling window statistics: Mean_7d, Mean_30d, Std_7d, Min_30d, Max_30d.

Windows are shifted by one day before rolling so that a given row's rolling
features only ever look at *prior* days -- otherwise the model would leak
same-day demand into its own predictors.
"""
from __future__ import annotations

import pandas as pd


def add_rolling_features(df: pd.DataFrame, target_column: str = "quantity_sold") -> pd.DataFrame:
    df = df.sort_values("record_date").copy()
    shifted = df[target_column].shift(1)

    df["rolling_mean_7d"] = shifted.rolling(window=7, min_periods=1).mean()
    df["rolling_mean_30d"] = shifted.rolling(window=30, min_periods=1).mean()
    df["rolling_std_7d"] = shifted.rolling(window=7, min_periods=1).std()
    df["rolling_min_30d"] = shifted.rolling(window=30, min_periods=1).min()
    df["rolling_max_30d"] = shifted.rolling(window=30, min_periods=1).max()

    return df
