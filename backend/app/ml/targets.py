"""Direct multi-horizon target construction.

Why this exists: the benchmark used to score models against the same-day
`quantity_sold` target, with `lag_1`/`lag_7`/`rolling_mean_7d` computed from
*actual* sales at every row -- a legitimate one-step-ahead backtest. But
production doesn't work that way. `training_task.py` has no future actuals
to compute those lag/rolling features for days after the forecast origin, so
`build_future_feature_frame` freezes them at their origin-day values for the
whole horizon. The benchmark was measuring a different, easier problem than
the one actually deployed -- train/serve skew, not leakage -- and it made
reported accuracy look roughly 3x better than what the platform delivers.

The fix: predict cumulative demand over the horizon directly, from features
that are all known at the forecast origin. That's exactly what a model
trained on origin-day features *can* honestly predict, and exactly what
`app.inventory.optimisation` needs (a single d_avg-shaped number), so the
benchmark and the deployed path are now measuring the same thing.
"""
from __future__ import annotations

import pandas as pd


def horizon_target_column(horizon: int) -> str:
    return f"y_h{horizon}"


def add_horizon_target(df: pd.DataFrame, horizon: int, target_column: str = "quantity_sold") -> pd.DataFrame:
    """Adds a forward-looking cumulative target column to `df`.

        y_h{horizon}[t] = sum(target_column[t+1 : t+1+horizon])

    i.e. row t's target is the total of the *next* `horizon` days, never
    including day t itself. Rows within `horizon` days of the end of the
    series don't have a complete future window, so they get NaN -- these
    must be dropped before training, not filled. There is no future data to
    fill them with, and filling would fabricate a target.

    `df` must already be sorted by `record_date` with a clean 0..n-1
    RangeIndex (build_feature_matrix's output satisfies this); this function
    re-sorts and re-indexes defensively regardless.
    """
    df = df.sort_values("record_date").reset_index(drop=True)
    target_col = horizon_target_column(horizon)

    # Forward-looking rolling sum via reverse -> backward rolling -> reverse.
    # backward rolling with a shift(1) at position j (in the reversed series)
    # sums the `horizon` values immediately *before* j -- which, undone back
    # to original order, is exactly the `horizon` values immediately *after*
    # the corresponding original position. See app/tests/test_targets.py for
    # a worked-index proof this lands on the right rows.
    reversed_series = df[target_column][::-1]
    reversed_rolled = reversed_series.shift(1).rolling(window=horizon, min_periods=horizon).sum()
    df[target_col] = reversed_rolled[::-1].to_numpy()

    return df
