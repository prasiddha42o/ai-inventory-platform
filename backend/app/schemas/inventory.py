import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.fields import Stock


class InventoryRecommendationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    product_id: uuid.UUID
    generated_at: datetime
    forecast_horizon_days: int
    predicted_demand: int
    current_stock: int
    safety_stock: int
    reorder_point: int
    recommended_purchase_qty: int
    urgency_status: str
    demand_std_source: str


class GenerateRecommendationRequest(BaseModel):
    service_level: float = Field(default=0.95, ge=0.5, le=0.9999)
    on_order: Stock = 0
    # how often this product's stock is reviewed/reordered; target stock has
    # to last until the *next* review, not just until the next delivery --
    # see app.inventory.optimisation's module docstring.
    review_period_days: int = Field(default=7, ge=0, le=365)
