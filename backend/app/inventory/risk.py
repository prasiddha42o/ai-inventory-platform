"""Stockout risk categorisation: CRITICAL / WARNING / OPTIMAL / OVERSTOCKED.

Tiers per the PRD:
  CRITICAL     projected stockout <= 3 days, or stock is already below safety stock
  WARNING      projected stockout in 4-7 days, or stock has dropped to/below ROP
  OVERSTOCKED  current stock exceeds max_stock by more than 30%
  OPTIMAL      none of the above -- stock is aligned with lead-time demand + buffer

Checked in that order: a product that's both below safety stock and (by
coincidence of the numbers) reads as overstocked is CRITICAL, not
OVERSTOCKED -- running out is the more urgent failure mode to surface.
"""
from __future__ import annotations


class UrgencyStatus:
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    OPTIMAL = "OPTIMAL"
    OVERSTOCKED = "OVERSTOCKED"


def classify_risk(
    current_stock: float,
    safety_stock_units: float,
    reorder_point_units: float,
    max_stock: float,
    days_of_supply: float | None,
    overstock_threshold_pct: float = 0.30,
) -> str:
    if current_stock <= safety_stock_units:
        return UrgencyStatus.CRITICAL
    if days_of_supply is not None and days_of_supply <= 3:
        return UrgencyStatus.CRITICAL

    if current_stock <= reorder_point_units:
        return UrgencyStatus.WARNING
    if days_of_supply is not None and days_of_supply <= 7:
        return UrgencyStatus.WARNING

    if max_stock > 0 and current_stock > max_stock * (1 + overstock_threshold_pct):
        return UrgencyStatus.OVERSTOCKED

    return UrgencyStatus.OPTIMAL
