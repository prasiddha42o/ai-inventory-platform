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
) -> list[Fold]:
    """Yields expanding-window folds over a date-sorted DataFrame.

    Fold i trains on rows [0, min_train_size + i*step) and tests on the next
    `horizon` rows immediately after -- never touching data from the future
    relative to that fold's training cutoff.
    """
    step = step or horizon
    df = df.sort_values("record_date").reset_index(drop=True)

    folds: list[Fold] = []
    cutoff = min_train_size
    fold_index = 0

    while cutoff + horizon <= len(df):
        train = df.iloc[:cutoff]
        test = df.iloc[cutoff : cutoff + horizon]
        folds.append(Fold(train=train, test=test, fold_index=fold_index))
        cutoff += step
        fold_index += 1

    return folds
