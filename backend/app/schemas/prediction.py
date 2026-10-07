from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.features.business_features import WEATHER_CODES

# Models that respect the business-driver overrides below. Prophet only
# conditions on the date and the LSTM and baselines only on past demand, so an
# override would silently do nothing for them.
OVERRIDE_AWARE_MODELS = {"linear_regression", "random_forest", "xgboost"}


class PredictionRequest(BaseModel):
    # protected_namespaces=() -- model_name/model_used are our field names,
    # not pydantic's internal model_* namespace (same fix as schemas/forecast.py)
    model_config = ConfigDict(protected_namespaces=())

    model_name: Literal[*sorted(OVERRIDE_AWARE_MODELS)] = "xgboost"
    forecast_date: date
    unit_price: Decimal | None = Field(default=None, ge=0, le=99_999_999)
    promo_active: bool | None = None
    discount_percentage: Decimal | None = Field(default=None, ge=0, le=100)
    is_holiday: bool | None = None
    weather_condition: Literal[*WEATHER_CODES] | None = None
    temperature_celsius: Decimal | None = Field(default=None, ge=-90, le=70)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_used: str
    forecast_date: date
    predicted_quantity: float
    features_used: dict
