"""Builds the single row a direct-multi-horizon model predicts from.

This used to build `horizon` synthetic future rows, one per day the (old)
same-day model needed to predict, carrying most feature values forward
unchanged since the actual future values aren't known yet -- a real
accuracy ceiling, documented at length in an earlier version of this
docstring.

That limitation doesn't apply anymore. Since app.ml.targets switched every
model to predicting *cumulative* demand over the next `horizon` days from a
single origin, the only input a tree/linear model needs is the most recent
day's features -- and those are real, already-computed values from actual
history, not a synthesized future row at all. There is nothing left to carry
forward or recompute: the origin row already has its own correct
day_of_week/month/lag/rolling/etc. Prophet and LSTM still take raw daily
history directly (app.ml.bench.DAILY_HISTORY_MODELS) and were never routed
through this function.
"""
from __future__ import annotations

import pandas as pd


def build_forecast_origin_row(history: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Returns the single most-recent row of `history`, restricted to
    `record_date` + `feature_columns`, as a 1-row DataFrame ready to hand to
    a direct-multi-horizon model's `predict()`.

    `history` must already be sorted ascending by `record_date` (build_feature_
    matrix's output satisfies this) and contain at least one row.
    """
    if history.empty:
        raise ValueError("Need at least one row of history to build a forecast origin")

    return history[["record_date"] + feature_columns].iloc[[-1]].reset_index(drop=True)
