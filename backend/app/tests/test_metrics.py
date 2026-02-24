import numpy as np
import pytest

from app.ml.metrics import compute_all_metrics, mae, mape, rmse, smape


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

    def test_handles_zero_true_value_without_exploding(self):
        y_true = np.array([0.0])
        y_pred = np.array([5.0])
        result = mape(y_true, y_pred)
        assert np.isfinite(result)


class TestSMAPE:
    def test_bounded_between_zero_and_two_hundred(self):
        y_true = np.array([0.0, 100.0])
        y_pred = np.array([100.0, 0.0])
        result = smape(y_true, y_pred)
        assert 0 <= result <= 200


class TestComputeAllMetrics:
    def test_returns_all_four_keys(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        result = compute_all_metrics(y_true, y_pred)
        assert set(result.keys()) == {"mae", "rmse", "mape", "smape"}
        assert all(isinstance(v, float) for v in result.values())
