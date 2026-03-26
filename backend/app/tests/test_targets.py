import numpy as np
import pandas as pd
import pytest

from app.ml.targets import add_horizon_target, horizon_target_column


@pytest.fixture
def daily_df() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    # quantity_sold = 0, 1, 2, ..., 19 -- easy to hand-verify any window sum
    return pd.DataFrame({"record_date": dates, "quantity_sold": range(20)})


class TestHorizonTargetColumn:
    def test_names_by_horizon(self):
        assert horizon_target_column(7) == "y_h7"
        assert horizon_target_column(14) == "y_h14"


class TestAddHorizonTarget:
    def test_every_row_matches_hand_computed_sum(self, daily_df):
        horizon = 3
        out = add_horizon_target(daily_df, horizon)
        col = horizon_target_column(horizon)
        quantity = daily_df["quantity_sold"].to_numpy()

        for t in range(len(daily_df) - horizon):
            expected = quantity[t + 1 : t + 1 + horizon].sum()
            assert out[col].iloc[t] == pytest.approx(expected), f"row {t}"

    def test_trailing_rows_lacking_a_full_window_are_nan(self, daily_df):
        horizon = 3
        out = add_horizon_target(daily_df, horizon)
        col = horizon_target_column(horizon)
        # the last `horizon` rows can't see `horizon` days of future data
        assert out[col].iloc[-horizon:].isna().all()
        assert out[col].iloc[: -horizon].notna().all()

    def test_never_includes_the_row_s_own_day(self, daily_df):
        # row t's target must start at t+1, not t -- off-by-one here would
        # silently fold today's own (unknown-at-forecast-time) value into
        # what's supposed to be a purely-future target.
        horizon = 1
        out = add_horizon_target(daily_df, horizon)
        col = horizon_target_column(horizon)
        quantity = daily_df["quantity_sold"].to_numpy()
        for t in range(len(daily_df) - horizon):
            assert out[col].iloc[t] == pytest.approx(quantity[t + 1])

    def test_row_count_unchanged(self, daily_df):
        out = add_horizon_target(daily_df, horizon=7)
        assert len(out) == len(daily_df)

    def test_resorts_defensively_by_record_date(self, daily_df):
        shuffled = daily_df.sample(frac=1, random_state=0).reset_index(drop=True)
        out = add_horizon_target(shuffled, horizon=3)
        assert out["record_date"].is_monotonic_increasing

    def test_custom_target_column_name(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        df = pd.DataFrame({"record_date": dates, "revenue": np.arange(10) * 2.5})
        out = add_horizon_target(df, horizon=2, target_column="revenue")
        col = horizon_target_column(2)
        assert out[col].iloc[0] == pytest.approx(2.5 + 5.0)
