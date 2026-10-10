from pydantic import BaseModel, Field


class ScenarioRequest(BaseModel):
    # -100% is "free"; there is no price below that to simulate
    price_change_pct: float = Field(default=0.0, ge=-100, le=500)
    lead_time_delta_days: int = Field(default=0, ge=-365, le=365)
    promo_active: bool | None = None
    service_level: float = Field(default=0.95, ge=0.5, le=0.9999)
    # same meaning and default as GenerateRecommendationRequest's, so a
    # no-change scenario sizes its order by the same rule as a real one
    review_period_days: int = Field(default=7, ge=0, le=365)


class ScenarioResponse(BaseModel):
    baseline_avg_daily_demand: float
    adjusted_avg_daily_demand: float
    adjusted_lead_time_days: float
    safety_stock: float
    reorder_point: float
    recommended_order_qty: float
    days_of_supply: float | None
    urgency_status: str
