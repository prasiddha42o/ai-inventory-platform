import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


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
    service_level: float = 0.95
    on_order: int = 0
