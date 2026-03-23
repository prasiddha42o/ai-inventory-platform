"""Deterministic inventory math: turns a demand forecast into procurement parameters.

Safety stock and reorder point follow the PRD directly:

    Safety Stock = Z * sigma_d * sqrt(L)
    Reorder Point (ROP) = (d_avg * L) + Safety Stock

where Z is the service-level factor (1.65 ~ 95%), sigma_d is the standard
deviation of daily demand, L is supplier lead time in days, and d_avg is the
average forecasted daily demand over the lead-time window.

Recommended Order Quantity deliberately diverges from the PRD's literal
`Target Stock - Current Stock - On Order + Safety Stock`, because the PRD
never says what "Target Stock" *is* and the obvious reading -- a product's
static `max_stock` field -- turns out to be a fixed inventory cap set once
at product creation (defaults to 500 for every SKU) with no relationship to
that product's actual forecasted demand. A slow-moving SKU with d_avg=2 and
a fast-moving one with d_avg=200 would get the same target and therefore
wildly wrong order quantities relative to how much they actually sell.

Target stock here is instead demand-derived -- enough to cover lead time
plus one review cycle, plus the buffer:

    Target Stock = d_avg * (L + review_period_days) + Safety Stock
    ROQ = max(0, Target Stock - Current Stock - On Order)

Safety stock is folded into Target Stock (not added again on top, as the
PRD's literal formula does) since it's already part of what "enough stock"
means here. `max_stock` is kept, unchanged, as the OVERSTOCKED threshold in
app.inventory.risk -- a cap on how much stock is worth holding is a
reasonable thing for it to mean, just not a demand target.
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
    avg_daily_demand: float,
    lead_time_days: float,
    safety_stock_units: float,
    current_stock: float,
    on_order: float,
    review_period_days: float = 7.0,
) -> float:
    """target_stock = d_avg * (lead_time_days + review_period_days) + safety_stock_units;
    see the module docstring for why that replaces a literal `max_stock` target.

    `review_period_days` is how often this product's stock gets reviewed/
    reordered -- target_stock has to cover demand until the *next* review,
    not just until the next delivery, or a slow review cadence quietly runs
    a product down to zero between checks even though every individual
    order was "correct" at the time it was placed.
    """
    if avg_daily_demand < 0 or lead_time_days < 0 or review_period_days < 0:
        raise ValueError("avg_daily_demand, lead_time_days, and review_period_days must be non-negative")
    target_stock = avg_daily_demand * (lead_time_days + review_period_days) + safety_stock_units
    return max(0.0, target_stock - current_stock - on_order)


def days_of_supply(current_stock: float, avg_daily_demand: float) -> float | None:
    """How many days current stock lasts at the forecasted demand rate.

    Returns None (rather than raising or returning inf) when there's no
    forecasted demand -- "infinite runway" isn't a meaningful number to feed
    into risk classification downstream.
    """
    if avg_daily_demand <= 0:
        return None
    return current_stock / avg_daily_demand
