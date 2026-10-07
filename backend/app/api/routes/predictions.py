"""Ad-hoc single-scenario prediction: "if price were $X and there's a promo on
this date, what does the model actually predict?" -- real model inference,
unlike /simulation's fast formula-based elasticity approximation (that one
stays formula-based deliberately; see app.simulation.whatif).

For a date k days past the last recorded sale, the model is trained with every
demand feature looking back from k days before each row (build_feature_matrix's
`lead`). That is what is really known when predicting k days out; next-day lags
would make the model trust a "yesterday" that doesn't exist yet.

Fits fresh on each request rather than reusing a training job's artifact: that
predicts a whole horizon's total, not one day.
"""
import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.queries import get_owned_product
from app.core.deps import get_current_user
from app.db.session import get_db
from app.features.time_features import FIXED_HOLIDAYS_MMDD
from app.ml.artifacts import fit_artifact
from app.ml.data_loading import fill_calendar, load_sales_frame, prepare_features
from app.models.user import User
from app.schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter(prefix="/api/v1/predictions", tags=["predictions"])

MIN_TRAINING_ROWS = 21
MAX_DAYS_AHEAD = 90


def _to_native(value):
    return value.item() if hasattr(value, "item") else value


def scenario_row(payload: PredictionRequest, last: pd.Series) -> dict:
    """The day to predict. Anything not overridden keeps its last known value,
    except the holiday flag, which the calendar knows."""

    def override(value, fallback):
        return fallback if value is None else float(value)

    promo = bool(last["is_promotion"]) if payload.promo_active is None else payload.promo_active
    # switching the promotion off also drops the discount that came with it
    last_discount = float(last["discount_percentage"]) if promo else 0.0
    return {
        "record_date": pd.Timestamp(payload.forecast_date),
        "quantity_sold": 0,  # placeholder: never a feature of, or a target for, this row
        "unit_price": override(payload.unit_price, float(last["unit_price"])),
        "is_promotion": promo,
        "discount_percentage": override(payload.discount_percentage, last_discount),
        "is_holiday": (
            payload.forecast_date.strftime("%m-%d") in FIXED_HOLIDAYS_MMDD
            if payload.is_holiday is None
            else payload.is_holiday
        ),
        "weather_condition": payload.weather_condition or last["weather_condition"],
        "temperature_celsius": override(payload.temperature_celsius, last["temperature_celsius"]),
    }


def predict_day(raw: pd.DataFrame, payload: PredictionRequest) -> tuple[float, dict]:
    """(predicted quantity, the features it was predicted from). Raises
    ValueError when the request can't be answered from this history."""
    if raw.empty:
        raise ValueError("No sales history to predict from")
    last = raw.iloc[-1]
    lead = (pd.Timestamp(payload.forecast_date) - last["record_date"]).days
    if lead < 1:
        raise ValueError(f"forecast_date must be after the most recent sales record ({last['record_date']:%Y-%m-%d})")
    if lead > MAX_DAYS_AHEAD:
        raise ValueError(f"forecast_date can be at most {MAX_DAYS_AHEAD} days after {last['record_date']:%Y-%m-%d}")

    history = raw
    if raw["temperature_celsius"].isna().all():
        # nothing to learn a temperature effect from, so an override is moot
        history = raw.drop(columns="temperature_celsius").assign(temperature_celsius=float("nan"))
        payload = payload.model_copy(update={"temperature_celsius": None})
        last = history.iloc[-1]

    target = pd.DataFrame([scenario_row(payload, last)])
    extended = fill_calendar(pd.concat([history, target], ignore_index=True))
    featured, columns = prepare_features(extended, min_rows=MIN_TRAINING_ROWS + lead, lead=lead)

    # the days between the last sale and the target are placeholders, not history
    training = featured[featured["record_date"] <= last["record_date"]]
    if len(training) < MIN_TRAINING_ROWS:
        raise ValueError(
            f"Not enough sales history to predict {lead} day(s) ahead: "
            f"{len(training)} usable days, need {MIN_TRAINING_ROWS}"
        )

    row = featured[columns].iloc[[-1]]
    artifact = fit_artifact(payload.model_name, training, training["quantity_sold"], columns)
    return float(artifact.predict(row)[0]), {c: _to_native(row.iloc[0][c]) for c in columns}


@router.post("/{product_id}", response_model=PredictionResponse)
def predict(
    product_id: uuid.UUID,
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionResponse:
    product = get_owned_product(db, product_id, current_user)
    try:
        quantity, features = predict_day(load_sales_frame(db, product.id), payload)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return PredictionResponse(
        model_used=payload.model_name,
        forecast_date=payload.forecast_date,
        predicted_quantity=round(quantity, 2),
        features_used=features,
    )
