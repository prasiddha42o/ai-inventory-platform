import math

import pytest

from app.inventory.optimisation import (
    days_of_supply,
    recommended_order_quantity,
    reorder_point,
    safety_stock,
    z_score_for_service_level,
)
from app.inventory.risk import UrgencyStatus, classify_risk


class TestSafetyStock:
    def test_matches_prd_formula_directly(self):
        # Z * sigma_d * sqrt(L)
        result = safety_stock(daily_demand_std=10, lead_time_days=9, z_score=1.65)
        assert result == pytest.approx(1.65 * 10 * math.sqrt(9))

    def test_zero_variance_gives_zero_safety_stock(self):
        assert safety_stock(daily_demand_std=0, lead_time_days=14, z_score=1.65) == 0.0

    def test_rejects_negative_inputs(self):
        with pytest.raises(ValueError):
            safety_stock(daily_demand_std=-1, lead_time_days=7)
        with pytest.raises(ValueError):
            safety_stock(daily_demand_std=1, lead_time_days=-7)


class TestReorderPoint:
    def test_matches_prd_formula_directly(self):
        # (d_avg * L) + Safety Stock
        result = reorder_point(avg_daily_demand=20, lead_time_days=7, safety_stock_units=15)
        assert result == pytest.approx(20 * 7 + 15)

    def test_zero_lead_time_equals_safety_stock(self):
        assert reorder_point(avg_daily_demand=50, lead_time_days=0, safety_stock_units=12) == 12


class TestRecommendedOrderQuantity:
    # target_stock = d_avg * (lead_time_days + review_period_days) + safety_stock_units
    # (deliberately *not* product.max_stock -- see app.inventory.optimisation's
    # module docstring for why a static per-product cap, disconnected from
    # actual demand, produced the same order quantity for a slow- and a
    # fast-moving SKU alike).

    def test_matches_demand_derived_target_formula(self):
        result = recommended_order_quantity(
            avg_daily_demand=20, lead_time_days=7, safety_stock_units=15, current_stock=100, on_order=20,
            review_period_days=7,
        )
        target_stock = 20 * (7 + 7) + 15
        assert result == pytest.approx(target_stock - 100 - 20)

    def test_floors_at_zero_when_overstocked(self):
        result = recommended_order_quantity(
            avg_daily_demand=5, lead_time_days=7, safety_stock_units=10, current_stock=500, on_order=0,
        )
        assert result == 0.0

    def test_on_order_reduces_recommended_quantity(self):
        base = recommended_order_quantity(
            avg_daily_demand=20, lead_time_days=7, safety_stock_units=10, current_stock=50, on_order=0,
        )
        with_on_order = recommended_order_quantity(
            avg_daily_demand=20, lead_time_days=7, safety_stock_units=10, current_stock=50, on_order=30,
        )
        assert with_on_order == pytest.approx(base - 30)

    def test_higher_demand_orders_more_for_the_same_current_stock(self):
        # the bug this replaces: a static max_stock target gave a slow SKU
        # (d_avg=2) and a fast one (d_avg=200) the same ROQ for the same
        # current_stock, even though the fast one runs out far sooner.
        slow = recommended_order_quantity(
            avg_daily_demand=2, lead_time_days=7, safety_stock_units=5, current_stock=50, on_order=0,
        )
        fast = recommended_order_quantity(
            avg_daily_demand=200, lead_time_days=7, safety_stock_units=5, current_stock=50, on_order=0,
        )
        assert fast > slow

    def test_zero_review_period_still_covers_lead_time(self):
        # review_period_days=0 degrades target_stock to d_avg*lead_time + SS,
        # i.e. plain lead-time coverage with no extra review-cycle buffer.
        result = recommended_order_quantity(
            avg_daily_demand=10, lead_time_days=7, safety_stock_units=15, current_stock=0, on_order=0,
            review_period_days=0,
        )
        assert result == pytest.approx(10 * 7 + 15)

    def test_rejects_negative_inputs(self):
        with pytest.raises(ValueError):
            recommended_order_quantity(
                avg_daily_demand=-1, lead_time_days=7, safety_stock_units=10, current_stock=0, on_order=0,
            )
        with pytest.raises(ValueError):
            recommended_order_quantity(
                avg_daily_demand=10, lead_time_days=7, safety_stock_units=10, current_stock=0, on_order=0,
                review_period_days=-1,
            )

    @pytest.mark.parametrize(
        "avg_daily_demand,lead_time_days,current_stock,safety_stock_units",
        [(20, 7, 10, 15), (0, 7, 0, 0), (200, 3, 5000, 50), (5, 0, 0, 0), (5, 14, 40, 20)],
    )
    def test_ordering_up_to_target_never_undershoots_reorder_point(
        self, avg_daily_demand, lead_time_days, current_stock, safety_stock_units
    ):
        # Regression guard for the bug this whole fix exists to close: ROQ
        # must always bring stock to at least the reorder point (with
        # on_order=0 -- see recommended_order_quantity's docstring for how
        # a nonzero on_order legitimately changes this).
        rop = reorder_point(avg_daily_demand, lead_time_days, safety_stock_units)
        roq = recommended_order_quantity(
            avg_daily_demand=avg_daily_demand,
            lead_time_days=lead_time_days,
            safety_stock_units=safety_stock_units,
            current_stock=current_stock,
            on_order=0,
        )
        assert current_stock + roq >= rop


class TestDaysOfSupply:
    def test_computes_runway_at_current_demand_rate(self):
        assert days_of_supply(current_stock=100, avg_daily_demand=25) == pytest.approx(4.0)

    def test_returns_none_for_zero_demand(self):
        assert days_of_supply(current_stock=100, avg_daily_demand=0) is None

    def test_returns_none_for_negative_demand(self):
        assert days_of_supply(current_stock=100, avg_daily_demand=-5) is None


class TestZScoreLookup:
    def test_known_service_levels(self):
        assert z_score_for_service_level(0.95) == 1.65
        assert z_score_for_service_level(0.99) == 2.33

    def test_other_service_levels_use_the_normal_distribution(self):
        # used to snap to the nearest listed level, so 99.9% got 99%'s buffer
        assert z_score_for_service_level(0.999) == pytest.approx(3.09, abs=0.01)
        assert z_score_for_service_level(0.5) == pytest.approx(0.0)


class TestRiskClassification:
    def test_below_safety_stock_is_critical(self):
        result = classify_risk(
            current_stock=5, safety_stock_units=20, reorder_point_units=100, max_stock=500, days_of_supply=10
        )
        assert result == UrgencyStatus.CRITICAL

    def test_three_days_of_supply_is_critical(self):
        result = classify_risk(
            current_stock=50, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=3
        )
        assert result == UrgencyStatus.CRITICAL

    def test_below_reorder_point_is_warning(self):
        result = classify_risk(
            current_stock=80, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=20
        )
        assert result == UrgencyStatus.WARNING

    def test_seven_days_of_supply_is_warning(self):
        result = classify_risk(
            current_stock=200, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=6
        )
        assert result == UrgencyStatus.WARNING

    def test_exceeding_max_stock_by_over_30_percent_is_overstocked(self):
        result = classify_risk(
            current_stock=700, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=None
        )
        assert result == UrgencyStatus.OVERSTOCKED

    def test_exceeding_max_stock_by_under_30_percent_is_optimal(self):
        result = classify_risk(
            current_stock=600, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=None
        )
        assert result == UrgencyStatus.OPTIMAL

    def test_well_stocked_is_optimal(self):
        result = classify_risk(
            current_stock=250, safety_stock_units=10, reorder_point_units=100, max_stock=500, days_of_supply=30
        )
        assert result == UrgencyStatus.OPTIMAL

    def test_stockout_risk_takes_priority_over_overstocked(self):
        # pathological but well-defined: below safety stock AND numerically above the
        # overstock threshold shouldn't happen with sane inputs, but CRITICAL must win
        result = classify_risk(
            current_stock=50, safety_stock_units=1000, reorder_point_units=1200, max_stock=10, days_of_supply=None
        )
        assert result == UrgencyStatus.CRITICAL
