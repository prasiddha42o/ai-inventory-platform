import pytest
from pydantic import ValidationError

from app.inventory import recommended_order_quantity, reorder_point, safety_stock
from app.schemas.simulation import ScenarioRequest
from app.simulation import ScenarioInputs, ScenarioResult, simulate_scenario


def run(scenario: ScenarioInputs | None = None, **overrides) -> ScenarioResult:
    kwargs = {
        "baseline_avg_daily_demand": 20.0,
        "daily_demand_std": 4.0,
        "base_lead_time_days": 9,
        "current_stock": 50,
        "max_stock": 500,
        "on_order": 0,
        **overrides,
    }
    return simulate_scenario(scenario=scenario or ScenarioInputs(), **kwargs)


class TestNoChangeScenario:
    def test_matches_the_inventory_engine(self):
        result = run()
        ss = safety_stock(4.0, 9, z_score=1.65)
        assert result.adjusted_avg_daily_demand == 20.0
        assert result.safety_stock == pytest.approx(ss, abs=0.01)
        assert result.reorder_point == pytest.approx(reorder_point(20.0, 9, ss), abs=0.01)
        assert result.recommended_order_qty == pytest.approx(
            recommended_order_quantity(20.0, 9, ss, current_stock=50, on_order=0), abs=0.01
        )

    def test_order_quantity_does_not_depend_on_max_stock(self):
        assert run(max_stock=100).recommended_order_qty == run(max_stock=5000).recommended_order_qty


class TestScenarioEffects:
    def test_price_cut_raises_demand_and_order(self):
        result = run(ScenarioInputs(price_change_pct=-10))
        assert result.adjusted_avg_daily_demand == pytest.approx(20 * 1.12)
        assert result.recommended_order_qty > run().recommended_order_qty

    def test_promo_applies_uplift(self):
        assert run(ScenarioInputs(promo_active=True)).adjusted_avg_daily_demand == pytest.approx(24.0)

    def test_slower_supplier_raises_reorder_point(self):
        assert run(ScenarioInputs(lead_time_delta_days=5)).reorder_point > run().reorder_point

    def test_longer_review_period_orders_more(self):
        assert run(review_period_days=14).recommended_order_qty == pytest.approx(
            run().recommended_order_qty + 7 * 20, abs=0.01
        )

    def test_lead_time_cannot_go_below_zero(self):
        assert run(ScenarioInputs(lead_time_delta_days=-30)).adjusted_lead_time_days == 0

    def test_extreme_price_rise_floors_demand_at_zero(self):
        result = run(ScenarioInputs(price_change_pct=100))
        assert result.adjusted_avg_daily_demand == 0
        assert result.safety_stock == 0
        assert result.recommended_order_qty == 0
        assert result.days_of_supply is None


class TestScenarioRequestBounds:
    @pytest.mark.parametrize(
        "field,value",
        [
            ("price_change_pct", -101),
            ("price_change_pct", float("nan")),
            ("service_level", 0),
            ("service_level", 1),
            ("review_period_days", -1),
        ],
    )
    def test_rejects_out_of_range(self, field, value):
        with pytest.raises(ValidationError):
            ScenarioRequest(**{field: value})
