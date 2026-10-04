from datetime import date, timedelta

import numpy as np
import pandas as pd

from app.ml.bench import benchmark_models
from app.ml.data_loading import fill_calendar, min_history_days, prepare_features
from app.ml.targets import add_horizon_target, horizon_target_column


def history(n: int, temperature=15.0, skip=()) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return fill_calendar(
        pd.DataFrame(
            [
                {
                    "record_date": date(2026, 1, 1) + timedelta(days=i), "quantity_sold": int(rng.poisson(20)),
                    "unit_price": 2.0, "is_promotion": True, "discount_percentage": 10.0, "is_holiday": False,
                    "weather_condition": None, "temperature_celsius": temperature,
                }
                for i in range(n)
                if i not in skip
            ]
        )
    )


class TestFillCalendar:
    def test_missing_day_is_zero_sales_and_not_a_promotion(self):
        filled = history(5, skip={2})
        gap = filled.iloc[2]
        assert len(filled) == 5
        assert gap["quantity_sold"] == 0
        assert not gap["is_promotion"] and gap["discount_percentage"] == 0
        assert gap["unit_price"] == 2.0

    def test_flag_columns_stay_boolean(self):
        assert history(5, skip={2})["is_promotion"].dtype == bool

    def test_gapless_history_is_unchanged(self):
        assert len(history(10)) == 10

    def test_empty(self):
        assert fill_calendar(pd.DataFrame()).empty


class TestPrepareFeatures:
    def test_missing_temperature_drops_the_column_not_the_rows(self):
        featured, columns = prepare_features(history(200, temperature=None))
        assert "temp" not in columns
        assert len(featured) == 200 - 30

    def test_partial_temperature_is_filled(self):
        raw = history(100)
        raw.loc[10:20, "temperature_celsius"] = np.nan
        featured, columns = prepare_features(raw)
        assert "temp" in columns and len(featured) == 100 - 30

    def test_long_lags_wait_for_enough_history(self):
        assert "lag_30" not in prepare_features(history(60))[1]
        assert "lag_90" not in prepare_features(history(150))[1]
        assert "lag_90" in prepare_features(history(270))[1]

    def test_optional_lags_never_eat_into_the_minimum(self):
        horizon, min_train = 30, 200
        n = min_history_days(horizon, min_train)  # 267: long enough for lag_30 by the 3x rule alone
        featured, columns = prepare_features(history(n), min_rows=min_train + 2 * horizon)
        assert "lag_30" not in columns
        assert len(featured) == min_train + 2 * horizon

    def test_minimum_history_really_is_enough_to_benchmark(self):
        horizon, min_train = 7, 30
        featured, columns = prepare_features(history(min_history_days(horizon, min_train)))
        target = horizon_target_column(horizon)
        frame = add_horizon_target(featured, horizon).dropna(subset=[target])
        results = benchmark_models(frame, ["linear_regression"], columns, target, horizon, min_train, max_workers=2)
        assert all(r.fold_metrics for r in results)
