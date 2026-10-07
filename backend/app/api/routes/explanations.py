import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.queries import forecast_rows, get_owned_product, latest_job
from app.core.deps import get_current_user
from app.db.session import get_db
from app.ml.artifacts import fit_artifact, load_artifact
from app.ml.data_loading import HORIZON_LEAD, load_sales_frame, prepare_features
from app.ml.targets import add_horizon_target, horizon_target_column
from app.models.user import User
from app.schemas.explanation import FeatureContributionOut, ForecastExplanationResponse
from app.xai.shap_explainer import (
    LINEAR_MODEL_NAMES,
    PROPHET_MODEL_NAME,
    TREE_MODEL_NAMES,
    explain_prediction,
    explain_prophet_forecast,
)

router = APIRouter(prefix="/api/v1/explanations", tags=["explanations"])

EXPLAINABLE_MODELS = TREE_MODEL_NAMES | LINEAR_MODEL_NAMES | {PROPHET_MODEL_NAME}


@router.get("/{product_id}", response_model=ForecastExplanationResponse)
def explain_latest_forecast(
    product_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ForecastExplanationResponse:
    """Explains the forecast currently shown for this product: its whole-horizon
    total, from the model that produced it, at the day it was made."""
    product = get_owned_product(db, product_id, current_user)
    job = latest_job(db, product.id)
    if job is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No forecast available yet -- run a training job first")
    forecast = forecast_rows(db, product.id, job.id)
    model_name, horizon = forecast[0].model_used, len(forecast)

    if model_name not in EXPLAINABLE_MODELS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"The current forecast came from '{model_name}', which works from past demand alone and "
            "has no business drivers to attribute it to.",
        )

    origin = pd.Timestamp(forecast[0].forecast_date) - pd.Timedelta(days=1)
    raw = load_sales_frame(db, product.id)
    raw = raw[raw["record_date"] <= origin] if not raw.empty else raw
    featured, columns = prepare_features(raw, lead=HORIZON_LEAD) if not raw.empty else (raw, [])
    if featured.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not enough clean history to explain a forecast")

    artifact = load_artifact(job.id, product.id)
    tuned = ((job.metrics_summary or {}).get(str(product.id)) or {}).get("tuned_hyperparameters") or {}

    if model_name == PROPHET_MODEL_NAME:
        if artifact is None:
            artifact = fit_artifact(model_name, featured, featured["quantity_sold"], columns, tuned)
        explanation = explain_prophet_forecast(artifact.estimator, [f.forecast_date for f in forecast])
    else:
        # No stored model (trained on another machine, say), or it used features
        # that edited history no longer supports: refit it the way training did.
        if artifact is None or not set(artifact.feature_columns) <= set(columns):
            target = horizon_target_column(horizon)
            frame = add_horizon_target(featured, horizon).dropna(subset=[target])
            if frame.empty:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not enough clean history to explain a forecast")
            artifact = fit_artifact(model_name, frame, frame[target], columns, tuned)

        features = featured[artifact.feature_columns].astype(float)
        row = features.iloc[[-1]]
        background = features.sample(min(30, len(features)), random_state=42)
        explanation = explain_prediction(
            artifact.estimator, artifact.transform(row), artifact.transform(background), display=row
        )

    return ForecastExplanationResponse(
        product_id=product.id,
        model_used=model_name,
        horizon_days=horizon,
        baseline=round(explanation.baseline, 2),
        predicted_total=round(explanation.predicted_total, 2),
        contributions=[
            FeatureContributionOut(feature=c.feature, value=round(c.value, 3), contribution=round(c.contribution, 2))
            for c in explanation.contributions
        ],
    )
