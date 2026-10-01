"""Real-time "what-if" scenario engine (Module 4).

NFR-PERF-01 wants scenario responses under 800ms, which rules out retraining
a model per slider tweak -- XGBoost/LSTM training alone can take seconds.
Instead this applies simple, transparent elasticity adjustments on top of a
product's already-known demand baseline (recent average + std dev), then
re-runs the same deterministic Module 2 formulas (safety stock/ROP/ROQ/risk)
that a real forecast would feed into. It trades ML-grade accuracy for
instant, explainable feedback -- appropriate for a manager exploring "what
if I drop the price 10%?" rather than committing to a new forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.inventory.optimisation import (
    days_of_supply,
    recommended_order_quantity,
    reorder_point,
    safety_stock,
    z_score_for_service_level,
)
from app.inventory.risk import classify_risk

# defaults are intentionally conservative, labeled clearly as assumptions in
# the API response rather than presented as measured elasticities
DEFAULT_PRICE_ELASTICITY = -1.2  # 1% price increase -> 1.2% demand decrease
DEFAULT_PROMO_UPLIFT_PCT = 20.0  # an active promotion lifts demand ~20%


@dataclass
class ScenarioInputs:
    price_change_pct: float = 0.0  # e.g. -10 for "price down 10%"
    lead_time_delta_days: int = 0  # e.g. +5 for "supplier is 5 days slower"
    promo_active: bool | None = None  # None = leave as currently observed
    price_elasticity: float = DEFAULT_PRICE_ELASTICITY
    promo_uplift_pct: float = DEFAULT_PROMO_UPLIFT_PCT


@dataclass
class ScenarioResult:
    baseline_avg_daily_demand: float
    adjusted_avg_daily_demand: float
    adjusted_lead_time_days: float
    safety_stock: float
    reorder_point: float
    recommended_order_qty: float
    days_of_supply: float | None
    urgency_status: str


def simulate_scenario(
    baseline_avg_daily_demand: float,
    daily_demand_std: float,
    base_lead_time_days: float,
    current_stock: float,
    max_stock: float,
    on_order: float,
    scenario: ScenarioInputs,
    service_level: float = 0.95,
    review_period_days: float = 7.0,
) -> ScenarioResult:
    demand_multiplier = 1.0 + (scenario.price_change_pct / 100.0) * scenario.price_elasticity
    if scenario.promo_active:
        demand_multiplier *= 1.0 + scenario.promo_uplift_pct / 100.0

    # linear elasticity goes negative past a large enough price rise (+84% at
    # the default -1.2); demand bottoms out at zero, and an unclamped
    # multiplier would also make adjusted_std negative, which safety_stock
    # rejects outright.
    demand_multiplier = max(0.0, demand_multiplier)

    adjusted_demand = baseline_avg_daily_demand * demand_multiplier
    adjusted_lead_time = max(0.0, base_lead_time_days + scenario.lead_time_delta_days)
    # demand variability scales with the level shift so safety stock doesn't
    # understate risk when the scenario pushes average demand up sharply
    adjusted_std = daily_demand_std * demand_multiplier

    z = z_score_for_service_level(service_level)
    ss = safety_stock(adjusted_std, adjusted_lead_time, z_score=z)
    rop = reorder_point(adjusted_demand, adjusted_lead_time, ss)
    roq = recommended_order_quantity(
        avg_daily_demand=adjusted_demand,
        lead_time_days=adjusted_lead_time,
        safety_stock_units=ss,
        current_stock=current_stock,
        on_order=on_order,
        review_period_days=review_period_days,
    )
    dos = days_of_supply(current_stock, adjusted_demand)
    risk = classify_risk(
        current_stock=current_stock,
        safety_stock_units=ss,
        reorder_point_units=rop,
        max_stock=max_stock,
        days_of_supply=dos,
    )

    return ScenarioResult(
        baseline_avg_daily_demand=round(baseline_avg_daily_demand, 2),
        adjusted_avg_daily_demand=round(adjusted_demand, 2),
        adjusted_lead_time_days=adjusted_lead_time,
        safety_stock=round(ss, 2),
        reorder_point=round(rop, 2),
        recommended_order_qty=round(roq, 2),
        days_of_supply=round(dos, 2) if dos is not None else None,
        urgency_status=risk,
    )
