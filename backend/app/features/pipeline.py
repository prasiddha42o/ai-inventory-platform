"""Combines the individual feature builders into one matrix per product.

FR-FEAT-01 wants a dynamic toggle for lag/temporal generation, so
`include_time` / `include_lags` let a caller (e.g. a fast "business drivers
only" scenario-simulation run) skip the more expensive windowed features.
"""
from __future__ import annotations

import pandas as pd

from app.features.business_features import add_business_features
from app.features.lag_features import DEFAULT_LAGS, add_lag_features
from app.features.rolling_features import add_rolling_features
from app.features.time_features import add_time_features


def build_feature_matrix(
    df: pd.DataFrame,
    *,
    include_time: bool = True,
    include_lags: bool = True,
    include_rolling: bool = True,
    include_business: bool = True,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Builds the full feature matrix for a single product's sales history.

    Expects one row per day for one product, with at least record_date and
    quantity_sold. Returns the input augmented with the requested feature
    groups; rows that don't yet have enough history for a lag/rolling window
    will contain NaNs in those columns (callers typically drop or impute
    before training).
    """
    out = df.sort_values("record_date").reset_index(drop=True)

    if include_time:
        out = add_time_features(out)
    if include_lags:
        out = add_lag_features(out, lags=lags)
    if include_rolling:
        out = add_rolling_features(out)
    if include_business:
        out = add_business_features(out)

    return out
