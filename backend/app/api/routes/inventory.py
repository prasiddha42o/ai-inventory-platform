import statistics
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.inventory import (
    classify_risk,
    days_of_supply,
    recommended_order_quantity,
    reorder_point,
    safety_stock,
    z_score_for_service_level,
)
from app.models.forecast_result import ForecastResult
from app.models.inventory_recommendation import InventoryRecommendation
from app.models.product import Product
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.models.user import User
from app.schemas.inventory import GenerateRecommendationRequest, InventoryRecommendationRead

router = APIRouter(prefix="/api/v1/inventory", tags=["inventory"])


def _get_owned_product(db: Session, product_id: uuid.UUID, user: User) -> Product:
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
    return product


def _latest_completed_job(db: Session, product: Product) -> TrainingJob | None:
    return db.scalar(
        select(TrainingJob)
        .join(ForecastResult, ForecastResult.job_id == TrainingJob.id)
        .where(ForecastResult.product_id == product.id, TrainingJob.status == TrainingJobStatus.COMPLETED)
        .order_by(TrainingJob.completed_at.desc())
        .limit(1)
    )


def _forecast_quantities(db: Session, product: Product, job: TrainingJob) -> list[float]:
    rows = db.scalars(
        select(ForecastResult.predicted_quantity)
        .where(ForecastResult.product_id == product.id, ForecastResult.job_id == job.id)
        .order_by(ForecastResult.forecast_date)
    ).all()
    return [float(q) for q in rows]


def _demand_std(db: Session, product: Product, job: TrainingJob) -> tuple[float, str]:
    """Returns (sigma_d, source). Prefers the per-day forecast-error sigma
    persisted onto the training job (app.workers.training_task) -- the
    model's own actual error, not the spread of its own predictions, which
    understates risk for a model that just forecasts a smooth/flat curve.
    Falls back to the std of historical demand only when no residual data
    exists yet (e.g. a job that predates this field, or a model with too few
    folds to compute one) -- and says so, rather than silently substituting
    a different number for the same field.
    """
    summary = (job.metrics_summary or {}).get(str(product.id)) or {}
    residual_std = summary.get("residual_std")
    if residual_std is not None:
        return float(residual_std), "model_residual"

    from app.ml.data_loading import load_sales_frame

    history = load_sales_frame(db, product.id)
    if len(history) > 1:
        return float(history["quantity_sold"].std(ddof=0)), "historical_fallback"
    return 0.0, "historical_fallback"


@router.post(
    "/recommendations/{product_id}/generate",
    response_model=InventoryRecommendationRead,
    status_code=status.HTTP_201_CREATED,
)
def generate_recommendation(
    product_id: uuid.UUID,
    payload: GenerateRecommendationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> InventoryRecommendation:
    product = _get_owned_product(db, product_id, current_user)

    job = _latest_completed_job(db, product)
    if job is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "No completed forecast available for this product yet -- run a training job first",
        )
    forecasted = _forecast_quantities(db, product, job)
    if not forecasted:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "No completed forecast available for this product yet -- run a training job first",
        )

    avg_daily_demand = statistics.fmean(forecasted)
    demand_std, demand_std_source = _demand_std(db, product, job)
    z = z_score_for_service_level(payload.service_level)

    ss = safety_stock(demand_std, product.lead_time_days, z_score=z)
    rop = reorder_point(avg_daily_demand, product.lead_time_days, ss)
    roq = recommended_order_quantity(
        avg_daily_demand=avg_daily_demand,
        lead_time_days=product.lead_time_days,
        safety_stock_units=ss,
        current_stock=product.current_stock,
        on_order=payload.on_order,
        review_period_days=payload.review_period_days,
    )
    dos = days_of_supply(product.current_stock, avg_daily_demand)
    risk = classify_risk(
        current_stock=product.current_stock,
        safety_stock_units=ss,
        reorder_point_units=rop,
        max_stock=product.max_stock,
        days_of_supply=dos,
    )

    recommendation = InventoryRecommendation(
        product_id=product.id,
        forecast_horizon_days=len(forecasted),
        predicted_demand=round(sum(forecasted)),
        current_stock=product.current_stock,
        safety_stock=round(ss),
        reorder_point=round(rop),
        recommended_purchase_qty=round(roq),
        urgency_status=risk,
        demand_std_source=demand_std_source,
    )
    db.add(recommendation)
    db.commit()
    db.refresh(recommendation)
    return recommendation


@router.get("/recommendations", response_model=list[InventoryRecommendationRead])
def list_recommendations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[InventoryRecommendation]:
    stmt = (
        select(InventoryRecommendation)
        .join(Product, Product.id == InventoryRecommendation.product_id)
        .where(Product.user_id == current_user.id)
        .order_by(InventoryRecommendation.generated_at.desc())
    )
    return list(db.scalars(stmt))


@router.get("/recommendations/{product_id}", response_model=InventoryRecommendationRead)
def get_latest_recommendation(
    product_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> InventoryRecommendation:
    product = _get_owned_product(db, product_id, current_user)
    stmt = (
        select(InventoryRecommendation)
        .where(InventoryRecommendation.product_id == product.id)
        .order_by(InventoryRecommendation.generated_at.desc())
        .limit(1)
    )
    recommendation = db.scalar(stmt)
    if recommendation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No recommendation generated for this product yet")
    return recommendation
