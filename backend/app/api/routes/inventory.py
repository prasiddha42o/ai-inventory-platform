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


def _latest_forecast_quantities(db: Session, product: Product) -> list[float]:
    latest_job_id = db.scalar(
        select(ForecastResult.job_id)
        .join(TrainingJob, TrainingJob.id == ForecastResult.job_id)
        .where(ForecastResult.product_id == product.id, TrainingJob.status == TrainingJobStatus.COMPLETED)
        .order_by(TrainingJob.completed_at.desc())
        .limit(1)
    )
    if latest_job_id is None:
        return []

    rows = db.scalars(
        select(ForecastResult.predicted_quantity)
        .where(ForecastResult.product_id == product.id, ForecastResult.job_id == latest_job_id)
        .order_by(ForecastResult.forecast_date)
    ).all()
    return [float(q) for q in rows]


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

    forecasted = _latest_forecast_quantities(db, product)
    if not forecasted:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "No completed forecast available for this product yet -- run a training job first",
        )

    avg_daily_demand = statistics.fmean(forecasted)
    demand_std = statistics.pstdev(forecasted) if len(forecasted) > 1 else 0.0
    z = z_score_for_service_level(payload.service_level)

    ss = safety_stock(demand_std, product.lead_time_days, z_score=z)
    rop = reorder_point(avg_daily_demand, product.lead_time_days, ss)
    roq = recommended_order_quantity(
        target_stock=product.max_stock,
        current_stock=product.current_stock,
        on_order=payload.on_order,
        safety_stock_units=ss,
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
