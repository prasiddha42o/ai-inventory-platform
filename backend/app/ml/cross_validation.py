"""Rolling-origin time-series cross-validation.

Standard k-fold CV shuffles rows and leaks the future into training folds --
wrong for time series. This expands a training window forward in fixed steps
and always evaluates on the next `horizon` days, which is what the PRD's
"rolling temporal cross-validation" is describing.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Fold:
    train: pd.DataFrame
    test: pd.DataFrame
    fold_index: int
    # everything known at the forecast origin (the day before `test` starts).
    # `train` is the prefix of it whose direct horizon targets are also fully
    # known by then; models that learn from daily demand can use all of it.
    history: pd.DataFrame


def rolling_splits(
    df: pd.DataFrame,
    horizon: int,
    min_train_size: int,
    step: int | None = None,
    gap: int | None = None,
) -> list[Fold]:
    """Yields expanding-window folds over a date-sorted DataFrame.

    `min_train_size`, `horizon`, `step`, and `gap` are all day-counts, and
    every fold boundary is computed from `record_date` values rather than
    row positions -- fold i tests on the `horizon` calendar days starting
    `min_train_size + i*step` days after the series' first date, and trains
    on rows whose date is more than `gap` days before that. Cutting on
    dates rather than `iloc` used to be equivalent only because
    nothing (now app.ml.data_loading.fill_calendar) was reindexing gaps out
    of the calendar yet -- a missing day would silently shift every
    row-position-based cutoff by one, handing a fold a day it thought was
    `cutoff` but wasn't. Cutting on dates directly means a fold's boundary
    means what it says even if a caller passes in ungapped-but-not-yet-
    reindexed history (an older ingested product, a hand-built test frame).

    Why `gap` exists at all: with a same-day target, train=[start,cutoff)
    and test=[cutoff,cutoff+horizon) never overlap on target values, so no
    gap was needed (gap=0 reduces to exactly that: train < cutoff, nothing
    excluded beyond the natural boundary). A direct horizon target
    (app.ml.targets) changes that -- row `t`'s target is sum(quantity_sold[
    t+1 : t+1+horizon]), i.e. it reaches all the way to day `t+horizon`
    *inclusive*. Training on a row where `t+horizon == cutoff` would still
    leak: that row's label already bakes in the real value for `cutoff`,
    the test window's own first day, even though the equality case looks
    like a clean boundary. `gap` (default `horizon`) excludes every
    training row whose target window reaches to or past `cutoff`: a row
    dated `t` is only used for training if `t + gap < cutoff` (strict).

    (An earlier version of this function used `t + gap <= cutoff`, a
    one-day-too-permissive boundary that included exactly the training row
    that leaks -- caught by app/tests/test_cross_validation.py asserting
    the invariant directly against real dates rather than trusting the
    inequality on paper.)
    """
    step = step or horizon
    gap = horizon if gap is None else gap
    df = df.sort_values("record_date").reset_index(drop=True)
    dates = pd.to_datetime(df["record_date"])
    start_date, end_date = dates.min(), dates.max()

    folds: list[Fold] = []
    day_offset = min_train_size
    fold_index = 0

    while True:
        cutoff_date = start_date + pd.Timedelta(days=day_offset)
        test_end_date = cutoff_date + pd.Timedelta(days=horizon)  # exclusive
        if test_end_date > end_date + pd.Timedelta(days=1):
            break

        # a row dated `t` qualifies for training iff t + gap < cutoff_date,
        # i.e. t < cutoff_date - gap days.
        train_cutoff_date = cutoff_date - pd.Timedelta(days=gap)
        train = df[dates < train_cutoff_date]
        test = df[(dates >= cutoff_date) & (dates < test_end_date)]

        if len(train) > 0:
            folds.append(Fold(train=train, test=test, fold_index=fold_index, history=df[dates < cutoff_date]))

        day_offset += step
        fold_index += 1

    return folds
