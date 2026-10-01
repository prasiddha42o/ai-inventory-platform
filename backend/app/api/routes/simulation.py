import statistics
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.models.product import Product
from app.models.sales_record import SalesRecord
from app.models.user import User
from app.schemas.simulation import ScenarioRequest, ScenarioResponse
from app.simulation.whatif import ScenarioInputs, simulate_scenario

router = APIRouter(prefix="/api/v1/simulation", tags=["simulation"])

RECENT_WINDOW_DAYS = 60


@router.post("/{product_id}", response_model=ScenarioResponse)
def run_scenario(
    product_id: uuid.UUID,
    payload: ScenarioRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ScenarioResponse:
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == current_user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")

    recent_quantities = db.scalars(
        select(SalesRecord.quantity_sold)
        .where(SalesRecord.product_id == product.id)
        .order_by(SalesRecord.record_date.desc())
        .limit(RECENT_WINDOW_DAYS)
    ).all()

    if not recent_quantities:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No sales history to baseline the simulation against")

    avg_demand = statistics.fmean(recent_quantities)
    demand_std = statistics.pstdev(recent_quantities) if len(recent_quantities) > 1 else 0.0

    result = simulate_scenario(
        baseline_avg_daily_demand=avg_demand,
        daily_demand_std=demand_std,
        base_lead_time_days=product.lead_time_days,
        current_stock=product.current_stock,
        max_stock=product.max_stock,
        on_order=0,
        scenario=ScenarioInputs(
            price_change_pct=payload.price_change_pct,
            lead_time_delta_days=payload.lead_time_delta_days,
            promo_active=payload.promo_active,
        ),
        service_level=payload.service_level,
        review_period_days=payload.review_period_days,
    )

    return ScenarioResponse(**result.__dict__)
