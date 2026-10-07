from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.api.routes.predictions import predict_day
from app.features.pipeline import build_feature_matrix
from app.ml.data_loading import HORIZON_LEAD, fill_calendar
from app.schemas.prediction import PredictionRequest

START = date(2026, 1, 1)


def history(n=120, temperature=15.0, quantity=lambda i: 20 + 10 * (i % 7 == 5), promo=lambda i: False) -> pd.DataFrame:
    return fill_calendar(
        pd.DataFrame(
            [
                {
                    "record_date": START + timedelta(days=i), "quantity_sold": quantity(i), "unit_price": 2.0,
                    "is_promotion": promo(i), "discount_percentage": 10.0 if promo(i) else 0.0, "is_holiday": False,
                    "weather_condition": None, "temperature_celsius": temperature,
                }
                for i in range(n)
            ]
        )
    )


def request(days_ahead=1, n=120, model="linear_regression", **extra) -> PredictionRequest:
    return PredictionRequest(model_name=model, forecast_date=START + timedelta(days=n - 1 + days_ahead), **extra)


class TestPredictDay:
    @pytest.mark.parametrize("days_ahead", [1, 10])
    def test_linear_model_follows_a_trend(self, days_ahead):
        quantity, _ = predict_day(history(quantity=lambda i: 2 * i), request(days_ahead))
        assert quantity == pytest.approx(2 * (119 + days_ahead), rel=0.05)

    # not linear: day_of_week is one 0-6 number, so it can't single out a weekday
    @pytest.mark.parametrize("model", ["random_forest", "xgboost"])
    @pytest.mark.parametrize("days_ahead", [1, 8])
    def test_learns_the_weekly_spike_at_any_lead(self, model, days_ahead):
        spike = next(d for d in range(days_ahead, days_ahead + 7) if (119 + d) % 7 == 5)
        quantity, _ = predict_day(history(), request(spike, model=model))
        assert quantity == pytest.approx(30, abs=3)

    def test_days_after_the_last_sale_are_not_read_as_zero_demand(self):
        _, features = predict_day(history(quantity=lambda i: 50), request(10))
        assert features["lag_1"] == 50
        assert features["rolling_min_30d"] == 50

    def test_missing_temperature(self):
        quantity, features = predict_day(history(temperature=None), request(3, temperature_celsius=30))
        assert np.isfinite(quantity) and "temp" not in features

    def test_features_are_json_safe(self):
        _, features = predict_day(history(60), request(5, n=60))
        assert all(isinstance(v, (int, float, bool)) and v == v for v in features.values())

    def test_promo_override_changes_the_prediction(self):
        promo = lambda i: i % 5 == 0  # noqa: E731
        raw = history(quantity=lambda i: 40 if i % 5 == 0 else 20, promo=promo)
        on, _ = predict_day(raw, request(2, promo_active=True, discount_percentage=10))
        off, _ = predict_day(raw, request(2, promo_active=False))
        assert on > off + 10

    def test_switching_promo_off_drops_its_discount(self):
        raw = history(promo=lambda i: i >= 100)
        assert predict_day(raw, request(1, promo_active=False))[1]["discount_percentage"] == 0

    @pytest.mark.parametrize("days_ahead,n,message", [(0, 120, "after the most recent"), (91, 120, "at most 90"), (1, 20, "Not enough")])
    def test_unanswerable_requests(self, days_ahead, n, message):
        with pytest.raises(ValueError, match=message):
            predict_day(history(n), request(days_ahead, n=n))

    def test_no_history(self):
        with pytest.raises(ValueError, match="No sales"):
            predict_day(pd.DataFrame(), request())


class TestLead:
    def test_lags_look_back_from_the_last_known_day(self):
        df = pd.DataFrame({"record_date": pd.date_range("2026-01-01", periods=40), "quantity_sold": np.arange(40.0)})
        out = build_feature_matrix(df, lead=5)
        assert out["lag_1"].iloc[-1] == 34  # 39 - 5
        assert out["quantity_sold"].iloc[-1] == 39  # the target itself is untouched

    def test_horizon_lead_sees_the_origin_day_and_nothing_after_it(self):
        df = pd.DataFrame({"record_date": pd.date_range("2026-01-01", periods=40), "quantity_sold": np.arange(40.0)})
        out = build_feature_matrix(df, lead=HORIZON_LEAD)
        assert out["lag_1"].iloc[1:].tolist() == out["quantity_sold"].iloc[1:].tolist()
        assert (out["rolling_max_30d"].iloc[1:] <= out["quantity_sold"].iloc[1:]).all()


@pytest.mark.parametrize(
    "field,value",
    [("model_name", "pytorch_lstm"), ("unit_price", -1), ("discount_percentage", 101), ("weather_condition", "lava")],
)
def test_request_rejects(field, value):
    with pytest.raises(ValidationError):
        PredictionRequest(**{"forecast_date": START, field: value})
