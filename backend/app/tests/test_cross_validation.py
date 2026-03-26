import numpy as np
import pandas as pd
import pytest

from app.ml.cross_validation import rolling_splits
from app.ml.targets import add_horizon_target, horizon_target_column


@pytest.fixture
def gapless_df() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    return pd.DataFrame({"record_date": dates, "quantity_sold": np.arange(100, dtype=float)})


@pytest.fixture
def gapped_df() -> pd.DataFrame:
    # a deliberately non-contiguous calendar -- rolling_splits must cut on
    # record_date, not row position, or these folds would silently be wrong
    dates = list(pd.date_range("2026-01-01", periods=100, freq="D"))
    del dates[40:45]
    return pd.DataFrame({"record_date": dates, "quantity_sold": np.arange(len(dates), dtype=float)})


class TestRollingSplitsBasics:
    def test_test_window_is_exactly_horizon_days(self, gapless_df):
        folds = rolling_splits(gapless_df, horizon=7, min_train_size=30)
        for fold in folds:
            span = (fold.test["record_date"].max() - fold.test["record_date"].min()).days
            assert span == 6  # 7 calendar days inclusive

    def test_folds_advance_by_step(self, gapless_df):
        folds = rolling_splits(gapless_df, horizon=7, min_train_size=30, step=7)
        starts = [f.test["record_date"].min() for f in folds]
        gaps = [(b - a).days for a, b in zip(starts, starts[1:])]
        assert all(g == 7 for g in gaps)

    def test_no_folds_when_history_shorter_than_min_train_plus_horizon(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        df = pd.DataFrame({"record_date": dates, "quantity_sold": range(10)})
        assert rolling_splits(df, horizon=7, min_train_size=30) == []


class TestRollingSplitsGap:
    def test_default_gap_equals_horizon(self, gapless_df):
        horizon = 7
        default_folds = rolling_splits(gapless_df, horizon=horizon, min_train_size=30)
        explicit_folds = rolling_splits(gapless_df, horizon=horizon, min_train_size=30, gap=horizon)
        assert len(default_folds) == len(explicit_folds)
        for a, b in zip(default_folds, explicit_folds):
            assert a.train["record_date"].max() == b.train["record_date"].max()

    def test_no_training_row_s_target_window_overlaps_the_test_window(self, gapless_df):
        # this is the leakage this whole `gap` parameter exists to prevent:
        # once `quantity_sold` is replaced by a direct horizon-cumulative
        # target, a training row whose target window reaches into the test
        # block would leak the test block's own values in as a label.
        horizon = 7
        target_col = horizon_target_column(horizon)
        featured = add_horizon_target(gapless_df, horizon).dropna(subset=[target_col])

        folds = rolling_splits(featured, horizon=horizon, min_train_size=20, gap=horizon)
        assert len(folds) > 0
        for fold in folds:
            train_max_date = fold.train["record_date"].max()
            test_min_date = fold.test["record_date"].min()
            # row `train_max_date`'s target reaches to train_max_date +
            # horizon *inclusive* -- strict `<` because landing exactly on
            # test_min_date still leaks that day's real value into the
            # label (see rolling_splits' docstring for the earlier,
            # one-day-too-permissive version of this boundary).
            assert train_max_date + pd.Timedelta(days=horizon) < test_min_date

    def test_zero_gap_allows_the_adjacent_row_into_training(self, gapless_df):
        horizon = 7
        gapped = rolling_splits(gapless_df, horizon=horizon, min_train_size=30, gap=horizon)
        ungapped = rolling_splits(gapless_df, horizon=horizon, min_train_size=30, gap=0)
        # gap=0 trains right up to the day before the test window -- a
        # larger train set (or equal, at the very first fold) than any
        # positive gap produces for the same cutoff.
        for g, u in zip(gapped, ungapped):
            assert len(u.train) >= len(g.train)


class TestRollingSplitsDateBased:
    def test_matches_position_based_result_on_a_gapless_calendar(self, gapless_df):
        # cutting on record_date should reproduce exactly what position-
        # based slicing would have, when the calendar has no gaps.
        horizon, min_train_size = 7, 30
        folds = rolling_splits(gapless_df, horizon=horizon, min_train_size=min_train_size)
        assert len(folds) > 0
        for fold in folds:
            assert len(fold.train) == (fold.train["record_date"].max() - gapless_df["record_date"].min()).days + 1
            assert len(fold.test) == horizon

    def test_gap_invariant_holds_even_with_missing_calendar_days(self, gapped_df):
        horizon = 7
        folds = rolling_splits(gapped_df, horizon=horizon, min_train_size=20, gap=horizon)
        assert len(folds) > 0
        for fold in folds:
            train_max_date = fold.train["record_date"].max()
            test_min_date = fold.test["record_date"].min()
            # strict: a training row whose target window's *last* day lands
            # exactly on test_min_date still leaks that day's real value
            # into the label -- equality is not a safe boundary here.
            assert train_max_date + pd.Timedelta(days=horizon) < test_min_date

    def test_test_window_never_includes_a_missing_day(self, gapped_df):
        missing_days = {pd.Timestamp("2026-01-01") + pd.Timedelta(days=d) for d in range(40, 45)}
        folds = rolling_splits(gapped_df, horizon=7, min_train_size=20)
        for fold in folds:
            assert not (set(fold.test["record_date"]) & missing_days)
