import numpy as np
import pandas as pd
import pytest

from app.features.business_features import add_business_features
from app.features.lag_features import add_lag_features
from app.features.pipeline import build_feature_matrix
from app.features.rolling_features import add_rolling_features
from app.features.time_features import add_time_features
from app.ml.data_loading import NON_FEATURE_COLUMNS


@pytest.fixture
def sales_df() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    return pd.DataFrame(
        {
            "record_date": dates,
            "quantity_sold": [10 + (i % 7) for i in range(40)],
            "unit_price": [2.50 + 0.01 * i for i in range(40)],
            "is_promotion": [i % 10 == 0 for i in range(40)],
            "temperature_celsius": [15.0 + (i % 5) for i in range(40)],
            "weather_condition": ["clear" if i % 3 else "rain" for i in range(40)],
        }
    )


class TestTimeFeatures:
    def test_adds_expected_columns(self, sales_df):
        out = add_time_features(sales_df)
        for col in ["day_of_week", "month", "quarter", "is_weekend", "is_holiday"]:
            assert col in out.columns

    def test_weekend_flag_matches_calendar(self, sales_df):
        out = add_time_features(sales_df)
        saturday = out[out["record_date"] == "2026-01-03"].iloc[0]
        assert bool(saturday["is_weekend"]) is True

    def test_new_years_day_flagged_as_holiday(self, sales_df):
        out = add_time_features(sales_df)
        jan1 = out[out["record_date"] == "2026-01-01"].iloc[0]
        assert bool(jan1["is_holiday"]) is True


class TestLagFeatures:
    def test_lag_1_shifts_by_one_day(self, sales_df):
        out = add_lag_features(sales_df, lags=(1,))
        assert out["lag_1"].iloc[1] == out["quantity_sold"].iloc[0]

    def test_first_row_has_nan_lags(self, sales_df):
        out = add_lag_features(sales_df, lags=(1, 7))
        assert out["lag_1"].iloc[0] != out["lag_1"].iloc[0]  # NaN != NaN
        assert out["lag_7"].iloc[0] != out["lag_7"].iloc[0]

    def test_lag_7_aligns_a_week_back(self, sales_df):
        out = add_lag_features(sales_df, lags=(7,))
        assert out["lag_7"].iloc[10] == out["quantity_sold"].iloc[3]


class TestRollingFeatures:
    def test_rolling_mean_excludes_current_day(self, sales_df):
        out = add_rolling_features(sales_df)
        # row 7 (index 7): mean of the 7 prior days (shifted), not including itself
        expected = sales_df["quantity_sold"].iloc[0:7].mean()
        assert out["rolling_mean_7d"].iloc[7] == pytest.approx(expected)

    def test_rolling_columns_present(self, sales_df):
        out = add_rolling_features(sales_df)
        for col in ["rolling_mean_7d", "rolling_std_7d", "rolling_min_30d", "rolling_max_30d"]:
            assert col in out.columns

    def test_min_periods_one_avoids_leading_nans(self, sales_df):
        out = add_rolling_features(sales_df)
        assert out["rolling_min_30d"].iloc[1] == out["rolling_min_30d"].iloc[1]  # not NaN


class TestBusinessFeatures:
    def test_price_delta_is_day_over_day_diff(self, sales_df):
        out = add_business_features(sales_df)
        assert out["price_delta"].iloc[0] == 0.0
        assert out["price_delta"].iloc[1] == pytest.approx(0.01)

    def test_promo_active_is_binary(self, sales_df):
        out = add_business_features(sales_df)
        assert set(out["promo_active"].unique()) <= {0, 1}

    def test_weather_code_maps_known_conditions(self, sales_df):
        out = add_business_features(sales_df)
        assert out.loc[out["weather_condition"] == "clear", "weather_code"].iloc[0] == 0
        assert out.loc[out["weather_condition"] == "rain", "weather_code"].iloc[0] == 2


class TestFeaturePipeline:
    def test_full_pipeline_produces_all_groups(self, sales_df):
        out = build_feature_matrix(sales_df)
        assert "day_of_week" in out.columns
        assert "lag_7" in out.columns
        assert "rolling_mean_7d" in out.columns
        assert "promo_active" in out.columns

    def test_toggles_skip_requested_groups(self, sales_df):
        out = build_feature_matrix(sales_df, include_lags=False, include_rolling=False)
        assert "lag_1" not in out.columns
        assert "rolling_mean_7d" not in out.columns
        assert "day_of_week" in out.columns

    def test_output_preserves_row_count(self, sales_df):
        out = build_feature_matrix(sales_df)
        assert len(out) == len(sales_df)


class TestNoSameDayLeakage:
    """Every lag_1/lag_7/.../rolling_* feature is supposed to describe
    *past* days only -- if one of them ever ends up computed from the
    current row's own quantity_sold (an indexing slip in a shift/rolling
    call, e.g.), a model trained on it would silently look far more
    accurate than it can actually be in production, where today's own
    demand is exactly what's unknown. This is the general form of the
    train/serve skew app.ml.targets exists to fix at the target-column
    level; this guards the feature-column side of the same failure mode.
    """

    def test_no_feature_correlates_with_same_day_target_above_threshold(self):
        # a longer, noisy series -- a short/deterministic fixture risks a
        # legitimate lagged feature coincidentally correlating near-1.0
        # with the periodic same-day pattern, a false alarm this guard
        # shouldn't be able to produce.
        rng = np.random.default_rng(0)
        n = 300
        dates = pd.date_range("2026-01-01", periods=n, freq="D")
        df = pd.DataFrame(
            {
                "record_date": dates,
                "quantity_sold": rng.normal(50, 10, n).clip(min=0),
                "unit_price": rng.normal(5, 0.5, n),
                "is_promotion": rng.random(n) > 0.85,
                "temperature_celsius": rng.normal(18, 6, n),
                "weather_condition": rng.choice(["clear", "rain", "snow"], n),
            }
        )

        featured = build_feature_matrix(df).dropna()
        feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]

        correlations = featured[feature_columns].corrwith(featured["quantity_sold"]).abs()
        offenders = correlations[correlations > 0.999]
        assert offenders.empty, f"feature(s) leaking same-day target: {offenders.to_dict()}"
