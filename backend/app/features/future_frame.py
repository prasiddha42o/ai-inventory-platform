"""Builds the feature frame for the horizon *after* known history, for models
that need an explicit X to predict against (everything except Prophet/LSTM,
which take the raw history + a date range instead).

The naive approach -- carry the last training row's feature values forward
unchanged for every future date -- silently produces a flat forecast for any
model whose predictions are sensitive to day_of_week/month/quarter/is_weekend/
is_holiday, since those would otherwise never change across the horizon even
though the actual calendar obviously does. This recomputes the calendar-
derived features per future date and only carries forward the columns that
genuinely can't be known ahead of time (price, promo, weather...).
"""
from __future__ import annotations

import pandas as pd

from app.features.time_features import FIXED_HOLIDAYS_MMDD, add_time_features

CALENDAR_DERIVED_COLUMNS = {"day_of_week", "month", "quarter", "is_weekend", "is_holiday"}


def build_future_feature_frame(history: pd.DataFrame, feature_columns: list[str], horizon: int) -> pd.DataFrame:
    """Returns a `horizon`-row frame with `record_date` plus every column in
    `feature_columns`, ready to hand to `model.predict()`.

    Lag/rolling features are *not* recursively updated across the horizon
    (each day still sees the last training row's lag/rolling values) -- true
    recursive multi-step forecasting would feed each day's own prediction
    back in as next day's lag_1 etc. That's a real accuracy ceiling on
    multi-day-ahead forecasts here, tracked as a roadmap item rather than
    silently pretended away; what this function fixes is the flatter, purely
    accidental staleness of calendar features that has nothing to do with
    that inherent limitation.
    """
    last_date = pd.to_datetime(history["record_date"]).max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
    future = pd.DataFrame({"record_date": future_dates})

    carry_forward_columns = [c for c in feature_columns if c not in CALENDAR_DERIVED_COLUMNS]
    for col in carry_forward_columns:
        future[col] = history[col].iloc[-1]

    future = add_time_features(future)
    # add_time_features only fills is_holiday when the column is absent, so
    # force a fresh recompute here rather than accepting a stale carried value.
    future["is_holiday"] = pd.to_datetime(future["record_date"]).dt.strftime("%m-%d").isin(FIXED_HOLIDAYS_MMDD)

    return future[["record_date"] + feature_columns]
