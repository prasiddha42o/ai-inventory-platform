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
    lead: int = 1,
) -> pd.DataFrame:
    """Builds the full feature matrix for a single product's sales history.

    Expects one row per day for one product, with at least record_date and
    quantity_sold. Returns the input augmented with the requested feature
    groups; rows that don't yet have enough history for a lag/rolling window
    will contain NaNs in those columns (callers typically drop or impute
    before training).

    `lead` is how many days ahead of the last known sale a row is predicted
    from. At the default 1, lag/rolling features look back from yesterday; at
    k, from k days ago -- lag_1 becomes "the most recent demand known then".
    Use 0 when the target starts *after* the row's day (app.ml.targets): that
    day's own demand is then known, and lag_1 is it. With a same-day target, 0
    would leak the answer.
    """
    out = df.sort_values("record_date").reset_index(drop=True)

    if include_time:
        out = add_time_features(out)
    actual = out["quantity_sold"]
    out["quantity_sold"] = actual.shift(lead - 1)
    if include_lags:
        out = add_lag_features(out, lags=lags)
    if include_rolling:
        out = add_rolling_features(out)
    out["quantity_sold"] = actual
    if include_business:
        out = add_business_features(out)

    return out
