import numpy as np
import pandas as pd
import pytest

from app.features.pipeline import build_feature_matrix
from app.ml.bench import (
    BASELINE_MODELS,
    ModelBenchResult,
    _train_and_evaluate_fold,
    benchmark_models,
    pick_best_model,
    residual_sigma,
)
from app.ml.cross_validation import rolling_splits
from app.ml.data_loading import NON_FEATURE_COLUMNS
from app.ml.targets import add_horizon_target, horizon_target_column


class TestModelBenchResultMeanMetrics:
    """Pure dataclass behavior -- no subprocess/model training involved."""

    def test_averages_each_metric_independently(self):
        result = ModelBenchResult(model_name="x")
        result.fold_metrics = [{"mae": 1.0, "rmse": 2.0}, {"mae": 3.0, "rmse": 4.0}]
        assert result.mean_metrics["mae"] == 2.0
        assert result.mean_metrics["rmse"] == pytest.approx(np.sqrt((2**2 + 4**2) / 2))  # pooled

    def test_none_values_are_excluded_from_their_own_average_not_the_whole_result(self):
        # a fold whose MASE couldn't be computed (no usable seasonal-naive
        # scale) shouldn't poison mae/rmse's averages, or silently turn
        # into a 0 that skews mase's own average either.
        result = ModelBenchResult(model_name="x")
        result.fold_metrics = [
            {"mae": 1.0, "mase": None},
            {"mae": 3.0, "mase": 0.5},
        ]
        mean = result.mean_metrics
        assert mean["mae"] == pytest.approx(2.0)
        assert mean["mase"] == pytest.approx(0.5)

    def test_mase_is_none_when_every_fold_s_mase_was_none(self):
        result = ModelBenchResult(model_name="x")
        result.fold_metrics = [{"mae": 1.0, "mase": None}, {"mae": 2.0, "mase": None}]
        assert result.mean_metrics["mase"] is None

    def test_empty_fold_metrics_returns_empty_dict(self):
        assert ModelBenchResult(model_name="x").mean_metrics == {}


class TestBenchmarkModelsAlwaysIncludesBaselines:
    def test_baselines_present_even_when_not_requested(self):
        # Deliberately small and single-fold: every (model, fold) pair pays a
        # fresh subprocess spin-up (max_tasks_per_child=1 -- see bench.py's
        # docstring for why), so this stays a small, fast smoke check of the
        # wiring rather than a real benchmark. The arithmetic itself (target
        # construction, fold boundaries, MASE, gap) is covered elsewhere
        # without paying that cost.
        rng = np.random.default_rng(1)
        n = 150  # long enough to survive lag_90's warmup dropna with a little to spare
        dates = pd.date_range("2026-01-01", periods=n, freq="D")
        raw = pd.DataFrame(
            {"record_date": dates, "quantity_sold": rng.normal(20, 3, n).clip(min=0), "unit_price": 5.0}
        )
        horizon = 7
        featured = build_feature_matrix(raw).dropna()
        feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
        target_col = horizon_target_column(horizon)
        target_frame = add_horizon_target(featured, horizon).dropna(subset=[target_col])

        results = benchmark_models(
            target_frame,
            model_names=["linear_regression"],  # baselines deliberately not requested
            feature_columns=feature_columns,
            target_column=target_col,
            horizon=horizon,
            min_train_size=len(target_frame) - horizon,  # exactly one fold
            max_workers=2,
        )

        names = {r.model_name for r in results}
        assert BASELINE_MODELS <= names
        assert "linear_regression" in names

        for result in results:
            assert result.fold_metrics, f"{result.model_name} produced no folds: {result.error}"
            assert "mase" in result.mean_metrics


class TestFairComparison:
    """Every model must be forecasting the same days and scored on the same total."""

    @pytest.mark.parametrize("horizon", [7, 10, 30])
    def test_seasonal_naive_is_perfect_on_a_perfectly_weekly_series(self, horizon):
        # It used to be trained up to `horizon` days before the test window and
        # scored on the window, i.e. on days it wasn't forecasting -- wrong
        # for any horizon that isn't a whole number of weeks.
        n = 150
        df = pd.DataFrame(
            {"record_date": pd.date_range("2026-01-01", periods=n), "quantity_sold": (np.arange(n) % 7) * 10.0}
        )
        for fold in rolling_splits(df, horizon=horizon, min_train_size=60):
            outcome = _train_and_evaluate_fold("seasonal_naive", [], "unused", fold, {}, horizon)
            assert outcome["residuals"] == [0.0]

    def test_direct_model_is_scored_on_the_same_total(self):
        n = 120
        df = pd.DataFrame(
            {"record_date": pd.date_range("2026-01-01", periods=n), "quantity_sold": np.arange(n, dtype=float)}
        )
        df["x"] = df["quantity_sold"]
        df = add_horizon_target(df, 7)  # y = 7x + 28: exactly linear
        folds = rolling_splits(df, horizon=7, min_train_size=40)
        assert folds[-1].test["record_date"].max() >= df["record_date"].max() - pd.Timedelta(days=6)
        for fold in folds:
            outcome = _train_and_evaluate_fold("linear_regression", ["x"], "y_h7", fold, {}, 7)
            assert outcome["residuals"][0] == pytest.approx(0, abs=1e-6)

    def test_history_ends_the_day_before_the_test_window(self):
        df = pd.DataFrame({"record_date": pd.date_range("2026-01-01", periods=80), "quantity_sold": 1.0})
        for fold in rolling_splits(df, horizon=7, min_train_size=30):
            gap = fold.test["record_date"].min() - fold.history["record_date"].max()
            assert gap == pd.Timedelta(days=1)


class TestPickBestModel:
    def test_a_model_that_failed_some_folds_cannot_win(self):
        flaky = ModelBenchResult("flaky", fold_metrics=[{"rmse": 1.0}])
        solid = ModelBenchResult("solid", fold_metrics=[{"rmse": 5.0}, {"rmse": 5.0}])
        assert pick_best_model([flaky, solid]).model_name == "solid"

    def test_nothing_succeeded(self):
        assert pick_best_model([ModelBenchResult("x")]) is None


class TestResidualSigma:
    def test_constant_bias_is_not_hidden(self):
        assert residual_sigma([-70.0, -70.0, -70.0], horizon=49) == pytest.approx(10.0)

    def test_too_few_residuals(self):
        assert residual_sigma([5.0], horizon=7) is None
