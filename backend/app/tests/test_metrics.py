import numpy as np
import pytest

from app.ml.metrics import (
    compute_all_metrics,
    mae,
    mape,
    mase,
    rmse,
    seasonal_naive_scale,
    seasonal_naive_total_scale,
    smape,
)


class TestMAE:
    def test_zero_error_for_perfect_predictions(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mae(y, y) == 0.0

    def test_matches_hand_computed_value(self):
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 18.0])
        assert mae(y_true, y_pred) == pytest.approx(2.0)


class TestRMSE:
    def test_zero_error_for_perfect_predictions(self):
        y = np.array([5.0, 15.0])
        assert rmse(y, y) == 0.0

    def test_penalizes_large_errors_more_than_mae(self):
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([1.0, 9.0])
        assert rmse(y_true, y_pred) > mae(y_true, y_pred)


class TestMAPE:
    def test_zero_for_perfect_predictions(self):
        y = np.array([10.0, 20.0])
        assert mape(y, y) == pytest.approx(0.0)

    def test_ten_percent_over_is_ten_percent_mape(self):
        y_true = np.array([100.0])
        y_pred = np.array([110.0])
        assert mape(y_true, y_pred) == pytest.approx(10.0)

    def test_zero_actuals_are_left_out(self):
        assert mape(np.array([0.0, 10.0]), np.array([5.0, 11.0])) == pytest.approx(10.0)

    def test_undefined_when_every_actual_is_zero(self):
        assert mape(np.array([0.0]), np.array([5.0])) is None


class TestSMAPE:
    def test_bounded_between_zero_and_two_hundred(self):
        y_true = np.array([0.0, 100.0])
        y_pred = np.array([100.0, 0.0])
        result = smape(y_true, y_pred)
        assert 0 <= result <= 200


class TestSeasonalNaiveScale:
    def test_matches_hand_computed_mean_seasonal_difference(self):
        # season=3: |y[3]-y[0]|, |y[4]-y[1]|, |y[5]-y[2]| = |4-1|,|2-5|,|9-2| = 3,3,7 -> mean 13/3
        series = np.array([1.0, 5.0, 2.0, 4.0, 2.0, 9.0])
        assert seasonal_naive_scale(series, season=3) == pytest.approx((3 + 3 + 7) / 3)

    def test_none_when_series_shorter_than_season(self):
        assert seasonal_naive_scale(np.array([1.0, 2.0]), season=7) is None

    def test_none_when_perfectly_flat_series_gives_zero_scale(self):
        # every seasonal difference is 0 -- nothing to scale against, not a
        # literal 0.0 that would make every MASE divide-by-zero
        assert seasonal_naive_scale(np.full(20, 5.0), season=7) is None


class TestMASE:
    def test_matches_mae_over_scale(self):
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 18.0])
        assert mase(y_true, y_pred, scale=4.0) == pytest.approx(mae(y_true, y_pred) / 4.0)

    def test_one_point_zero_means_exactly_as_good_as_the_naive_scale(self):
        y_true = np.array([10.0])
        y_pred = np.array([14.0])
        assert mase(y_true, y_pred, scale=4.0) == pytest.approx(1.0)

    def test_none_when_scale_is_none(self):
        assert mase(np.array([1.0]), np.array([2.0]), scale=None) is None

    def test_none_when_scale_is_zero_not_a_zero_division_error(self):
        assert mase(np.array([1.0]), np.array([2.0]), scale=0.0) is None


class TestComputeAllMetrics:
    def test_returns_all_five_keys(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        result = compute_all_metrics(y_true, y_pred, mase_scale=0.5)
        assert set(result.keys()) == {"mae", "rmse", "mape", "smape", "mase"}
        assert all(isinstance(v, float) for v in result.values())

    def test_mase_is_none_without_a_scale(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        result = compute_all_metrics(y_true, y_pred)
        assert result["mase"] is None


class TestSeasonalNaiveTotalScale:
    def test_weekly_pattern_with_weekly_step(self):
        # every week's total is 7 more than the last, and naive predicts last week's
        series = np.repeat(np.arange(10.0), 7)
        assert seasonal_naive_total_scale(series, horizon=7) == pytest.approx(7.0)

    def test_horizon_not_a_multiple_of_the_season(self):
        assert seasonal_naive_total_scale(np.arange(100) % 7 * 1.0, horizon=10) is None  # naive is exact

    def test_too_short(self):
        assert seasonal_naive_total_scale(np.ones(10), horizon=7) is None
