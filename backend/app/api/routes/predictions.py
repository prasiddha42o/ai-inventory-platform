"""Ad-hoc single-scenario prediction: "if price were $X and there's a promo on
this date, what does the model actually predict?" -- real model inference,
unlike /simulation's fast formula-based elasticity approximation (that one
stays formula-based deliberately; see app.simulation.whatif).

The override row is appended to real history and run through the exact same
build_feature_matrix() pipeline everything else uses, so lag/rolling
features are computed from genuine trailing history rather than carried
forward naively -- more accurate than the multi-day horizon forecast in
training_task.py can afford to be, since here there's only ever one row to
resolve, not N days serialized ahead.

Deliberately does *not* reuse a training job's persisted artifact
(app.ml.artifacts) even though one may exist for this product: a job's
artifact is trained against the direct multi-horizon target (app.ml.targets
-- cumulative demand over the next `horizon` days), while this endpoint
predicts a single specific `forecast_date`'s same-day quantity_sold. Those
are different quantities; predicting through the horizon-target artifact
here would silently return a several-day sum labeled as one day's demand.
It still goes through app.ml.artifacts.fit_artifact (fit fresh, same-day
target, every request) rather than a bare ForecastModel.fit -- gets the
same imputer/scaler this way, which matters here specifically because
`target_row` (unlike `training_rows`) is never dropna'd: a product with too
little history for a long lag feature (e.g. lag_90) would otherwise hand
several tabular models a NaN and get a raised exception instead of a
prediction.
"""
import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.features.pipeline import build_feature_matrix
from app.features.time_features import FIXED_HOLIDAYS_MMDD
from app.ml.artifacts import fit_artifact
from app.ml.data_loading import NON_FEATURE_COLUMNS, load_sales_frame
from app.ml.models.registry import MODEL_REGISTRY, get_model
from app.models.product import Product
from app.models.user import User
from app.schemas.prediction import OVERRIDE_AWARE_MODELS, PredictionRequest, PredictionResponse

router = APIRouter(prefix="/api/v1/predictions", tags=["predictions"])

MIN_HISTORY_ROWS = 30


def _to_native(value):
    return value.item() if hasattr(value, "item") else value


@router.post("/{product_id}", response_model=PredictionResponse)
def predict(
    product_id: uuid.UUID,
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> PredictionResponse:
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == current_user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")

    if payload.model_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown model '{payload.model_name}'. Available: {available}")

    raw = load_sales_frame(db, product.id)
    if len(raw) < MIN_HISTORY_ROWS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Need at least {MIN_HISTORY_ROWS} days of sales history to predict against, have {len(raw)}",
        )
    raw = raw.sort_values("record_date").reset_index(drop=True)
    last_row = raw.iloc[-1]

    if pd.Timestamp(payload.forecast_date) <= last_row["record_date"]:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"forecast_date must be after the most recent sales record ({last_row['record_date']:%Y-%m-%d})",
        )

    last_temp = last_row["temperature_celsius"]
    override_row = {
        "record_date": pd.Timestamp(payload.forecast_date),
        "quantity_sold": 0,  # placeholder -- excluded from features, never used as a training target
        "unit_price": float(payload.unit_price) if payload.unit_price is not None else float(last_row["unit_price"]),
        "is_promotion": (
            payload.promo_active if payload.promo_active is not None else bool(last_row["is_promotion"])
        ),
        "discount_percentage": (
            float(payload.discount_percentage)
            if payload.discount_percentage is not None
            else float(last_row["discount_percentage"] or 0)
        ),
        "is_holiday": (
            payload.is_holiday
            if payload.is_holiday is not None
            else payload.forecast_date.strftime("%m-%d") in FIXED_HOLIDAYS_MMDD
        ),
        "weather_condition": payload.weather_condition or last_row["weather_condition"],
        "temperature_celsius": (
            float(payload.temperature_celsius)
            if payload.temperature_celsius is not None
            else (float(last_temp) if pd.notna(last_temp) else 15.0)
        ),
    }

    combined = pd.concat([raw, pd.DataFrame([override_row])], ignore_index=True)
    engineered = build_feature_matrix(combined)
    feature_columns = [c for c in engineered.columns if c not in NON_FEATURE_COLUMNS]

    target_row = engineered.iloc[[-1]]
    training_rows = engineered.iloc[:-1].dropna()
    if training_rows.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not enough clean history to train against")

    if payload.model_name in OVERRIDE_AWARE_MODELS:
        # Same-day target (quantity_sold), *not* the horizon-cumulative one
        # training jobs persist artifacts for -- see this module's docstring
        # for why those can't be reused here.
        artifact = fit_artifact(payload.model_name, training_rows, training_rows["quantity_sold"], feature_columns)
        prediction = artifact.predict(target_row[feature_columns])[0]
    else:
        # Prophet/LSTM: always refit fresh here rather than reusing a
        # persisted artifact -- their prediction depends on the *current*
        # full history's internal state (Prophet's fitted seasonality,
        # LSTM's last hidden window), which a training-job artifact from
        # however long ago no longer reflects once new sales rows exist.
        # The overrides above are still computed (and returned in
        # features_used, for transparency) but neither model conditions on
        # them -- see OVERRIDE_AWARE_MODELS docstring in schemas/prediction.py.
        model = get_model(payload.model_name)
        model.fit(training_rows, training_rows["quantity_sold"])
        prediction = model.predict(target_row)[0]

    return PredictionResponse(
        model_used=payload.model_name,
        forecast_date=payload.forecast_date,
        predicted_quantity=round(float(prediction), 2),
        features_used={col: _to_native(target_row.iloc[0][col]) for col in feature_columns},
    )
