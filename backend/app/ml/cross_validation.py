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

    Fold i tests on rows [cutoff, cutoff+horizon) and trains on rows
    [0, cutoff-gap) -- never touching data whose *target* window overlaps
    the test window, which is what "never touch data from the future"
    actually requires once `df` carries a direct multi-horizon target
    (app.ml.targets) rather than a same-day one.

    Why `gap` exists at all: with a same-day target, train=[0,cutoff) and
    test=[cutoff,cutoff+horizon) never overlap on target values, so no gap
    was needed. A direct horizon target changes that -- row `cutoff-1`'s
    target is sum(quantity_sold[cutoff : cutoff+horizon)), i.e. it's built
    *from* the test window. Training on that row would leak the test
    window's own values into the model as a label. `gap` (default `horizon`)
    excludes every training row whose target window reaches into or past
    `cutoff`: a row `t` is only used for training if `t + horizon <= cutoff`.
    """
    step = step or horizon
    gap = horizon if gap is None else gap
    df = df.sort_values("record_date").reset_index(drop=True)

    folds: list[Fold] = []
    cutoff = min_train_size
    fold_index = 0

    while cutoff + horizon <= len(df):
        # rows satisfying t + gap <= cutoff, i.e. t <= cutoff - gap, i.e.
        # the first (cutoff - gap + 1) rows (0-indexed) -- clamped at 0 so an
        # early cutoff with a large gap just yields an empty (skipped) fold
        # rather than a negative slice.
        train_end = max(0, cutoff - gap + 1)
        train = df.iloc[:train_end]
        test = df.iloc[cutoff : cutoff + horizon]
        if len(train) > 0:
            folds.append(Fold(train=train, test=test, fold_index=fold_index))
        cutoff += step
        fold_index += 1

    return folds
