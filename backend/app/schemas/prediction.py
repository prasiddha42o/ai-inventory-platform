from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

# Models that actually respect the business-driver overrides below. Prophet
# only conditions on the date (plus whatever extra_regressors it was
# constructed with, none by default here) and the LSTM is purely
# autoregressive on its own target history -- neither reads price/promo/
# weather features at predict time, so letting a user "override" them for
# those two would silently do nothing. Kept out of the picker rather than
# accepted-and-ignored.
OVERRIDE_AWARE_MODELS = {"linear_regression", "random_forest", "xgboost"}


class PredictionRequest(BaseModel):
    # protected_namespaces=() -- model_name/model_used are our field names,
    # not pydantic's internal model_* namespace (same fix as schemas/forecast.py)
    model_config = ConfigDict(protected_namespaces=())

    model_name: str = "xgboost"
    forecast_date: date
    unit_price: Decimal | None = None
    promo_active: bool | None = None
    discount_percentage: Decimal | None = None
    is_holiday: bool | None = None
    weather_condition: str | None = None
    temperature_celsius: Decimal | None = None


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_used: str
    forecast_date: date
    predicted_quantity: float
    features_used: dict
