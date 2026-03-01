"""Deterministic inventory math: turns a demand forecast into procurement parameters.

Formulas follow the PRD directly:

    Safety Stock = Z * sigma_d * sqrt(L)
    Reorder Point (ROP) = (d_avg * L) + Safety Stock
    Recommended Order Quantity (ROQ) = max(0, Target Stock - Current Stock - On Order + Safety Stock)

where Z is the service-level factor (1.65 ~ 95%), sigma_d is the standard
deviation of daily demand, L is supplier lead time in days, and d_avg is the
average forecasted daily demand over the lead-time window.
"""
from __future__ import annotations

import math

# common service levels -> Z-scores, for callers that want to pick by
# percentage rather than looking up the Z-score themselves
SERVICE_LEVEL_Z_SCORES: dict[float, float] = {
    0.90: 1.28,
    0.95: 1.65,
    0.975: 1.96,
    0.99: 2.33,
}


def z_score_for_service_level(service_level: float) -> float:
    if service_level in SERVICE_LEVEL_Z_SCORES:
        return SERVICE_LEVEL_Z_SCORES[service_level]
    closest = min(SERVICE_LEVEL_Z_SCORES, key=lambda level: abs(level - service_level))
    return SERVICE_LEVEL_Z_SCORES[closest]


def safety_stock(daily_demand_std: float, lead_time_days: float, z_score: float = 1.65) -> float:
    if daily_demand_std < 0 or lead_time_days < 0:
        raise ValueError("daily_demand_std and lead_time_days must be non-negative")
    return z_score * daily_demand_std * math.sqrt(lead_time_days)


def reorder_point(avg_daily_demand: float, lead_time_days: float, safety_stock_units: float) -> float:
    if avg_daily_demand < 0 or lead_time_days < 0:
        raise ValueError("avg_daily_demand and lead_time_days must be non-negative")
    return (avg_daily_demand * lead_time_days) + safety_stock_units


def recommended_order_quantity(
    target_stock: float,
    current_stock: float,
    on_order: float,
    safety_stock_units: float,
) -> float:
    return max(0.0, target_stock - current_stock - on_order + safety_stock_units)


def days_of_supply(current_stock: float, avg_daily_demand: float) -> float | None:
    """How many days current stock lasts at the forecasted demand rate.

    Returns None (rather than raising or returning inf) when there's no
    forecasted demand -- "infinite runway" isn't a meaningful number to feed
    into risk classification downstream.
    """
    if avg_daily_demand <= 0:
        return None
    return current_stock / avg_daily_demand
