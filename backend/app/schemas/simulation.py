from pydantic import BaseModel


class ScenarioRequest(BaseModel):
    price_change_pct: float = 0.0
    lead_time_delta_days: int = 0
    promo_active: bool | None = None
    service_level: float = 0.95


class ScenarioResponse(BaseModel):
    baseline_avg_daily_demand: float
    adjusted_avg_daily_demand: float
    adjusted_lead_time_days: float
    safety_stock: float
    reorder_point: float
    recommended_order_qty: float
    days_of_supply: float | None
    urgency_status: str
