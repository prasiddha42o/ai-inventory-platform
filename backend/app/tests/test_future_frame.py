import pandas as pd
import pytest

from app.features.future_frame import build_forecast_origin_row


@pytest.fixture
def history() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    return pd.DataFrame(
        {
            "record_date": dates,
            "lag_1": range(10),
            "rolling_mean_7d": [float(i) * 1.5 for i in range(10)],
            "unrelated_column": ["x"] * 10,
        }
    )


class TestBuildForecastOriginRow:
    def test_returns_a_single_row(self, history):
        out = build_forecast_origin_row(history, feature_columns=["lag_1", "rolling_mean_7d"])
        assert len(out) == 1

    def test_uses_the_most_recent_row(self, history):
        out = build_forecast_origin_row(history, feature_columns=["lag_1", "rolling_mean_7d"])
        assert out["lag_1"].iloc[0] == history["lag_1"].iloc[-1]
        assert out["record_date"].iloc[0] == history["record_date"].iloc[-1]

    def test_only_keeps_record_date_and_requested_feature_columns(self, history):
        out = build_forecast_origin_row(history, feature_columns=["lag_1"])
        assert set(out.columns) == {"record_date", "lag_1"}
        assert "unrelated_column" not in out.columns
        assert "rolling_mean_7d" not in out.columns

    def test_raises_on_empty_history(self):
        empty = pd.DataFrame(columns=["record_date", "lag_1"])
        with pytest.raises(ValueError):
            build_forecast_origin_row(empty, feature_columns=["lag_1"])
