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
    app.ingestion.cleaning.reindex_daily_calendar wasn't reindexing gaps out
    of the calendar yet -- a missing day would silently shift every
    row-position-based cutoff by one, handing a fold a day it thought was
    `cutoff` but wasn't. Cutting on dates directly means a fold's boundary
    means what it says even if a caller passes in ungapped-but-not-yet-
    reindexed history (an older ingested product, a hand-built test frame).

    Why `gap` exists at all: with a same-day target, train=[start,cutoff)
    and test=[cutoff,cutoff+horizon) never overlap on target values, so no
    gap was needed. A direct horizon target (app.ml.targets) changes that --
    the day before `cutoff`'s target is sum(quantity_sold[cutoff :
    cutoff+horizon)), i.e. it's built *from* the test window. Training on
    that row would leak the test window's own values into the model as a
    label. `gap` (default `horizon`) excludes every training row whose
    target window reaches into or past `cutoff`: a row dated `t` is only
    used for training if `t + horizon <= cutoff`.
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

        # a row dated `t` qualifies for training iff t + gap <= cutoff_date,
        # i.e. t < cutoff_date - gap + 1 day, i.e. t < cutoff_date - (gap-1) days
        train_cutoff_date = cutoff_date - pd.Timedelta(days=gap - 1)
        train = df[dates < train_cutoff_date]
        test = df[(dates >= cutoff_date) & (dates < test_end_date)]

        if len(train) > 0:
            folds.append(Fold(train=train, test=test, fold_index=fold_index))

        day_offset += step
        fold_index += 1

    return folds
