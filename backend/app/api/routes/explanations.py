import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.features.pipeline import build_feature_matrix
from app.ml.data_loading import NON_FEATURE_COLUMNS, load_sales_frame
from app.ml.models.registry import get_model
from app.models.forecast_result import ForecastResult
from app.models.product import Product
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
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == current_user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")

    latest_forecast = db.scalar(
        select(ForecastResult)
        .where(ForecastResult.product_id == product.id)
        .order_by(ForecastResult.forecast_date.desc())
        .limit(1)
    )
    if latest_forecast is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No forecast available yet -- run a training job first")

    if latest_forecast.model_used not in EXPLAINABLE_MODELS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"'{latest_forecast.model_used}' doesn't support feature attribution here -- "
            "LSTM predictions aren't attributable to individual feature values or named "
            "components the way a tabular model's SHAP values or Prophet's own trend/"
            "seasonality/regressor decomposition are.",
        )

    raw = load_sales_frame(db, product.id)
    featured = build_feature_matrix(raw).dropna()
    feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
    if featured.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not enough clean history to explain a forecast")

    model = get_model(latest_forecast.model_used)

    if latest_forecast.model_used == PROPHET_MODEL_NAME:
        # Prophet fits on the raw daily frame (record_date + quantity_sold),
        # same as training_task.py's production fit for it -- there's no
        # engineered-feature/target mismatch here the way there is for
        # tree/linear models, since Prophet was never routed through the
        # direct multi-horizon target to begin with (app.ml.bench.
        # DAILY_HISTORY_MODELS).
        model.fit(featured, featured["quantity_sold"])
        explanation = explain_prophet_forecast(model, latest_forecast.forecast_date)
    else:
        model.fit(featured[feature_columns], featured["quantity_sold"])
        row = featured[feature_columns].iloc[[-1]]
        background = featured[feature_columns].sample(min(30, len(featured)), random_state=42)
        explanation = explain_prediction(model, row, background)

    return ForecastExplanationResponse(
        product_id=product.id,
        model_used=latest_forecast.model_used,
        baseline=round(explanation.baseline, 2),
        predicted_total=round(explanation.predicted_total, 2),
        contributions=[
            FeatureContributionOut(feature=c.feature, value=round(c.value, 3), contribution=round(c.contribution, 2))
            for c in explanation.contributions
        ],
    )
