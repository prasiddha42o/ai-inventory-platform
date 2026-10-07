"""Benchmarks candidate models against rolling CV folds and picks a winner.

Every model answers the same question at each fold's forecast origin: what is
total demand over the next `horizon` days? Tree/linear models predict that
total directly from the origin day's features, trained on rows whose own
totals were already known at the origin. Prophet, LSTM and the two baselines
are fit on all daily demand up to the origin and forecast each day, which is
then summed. All are scored against the same actual total.

BASELINE_MODELS always run alongside whatever candidate models a caller
selects: a candidate that can't beat them isn't earning its complexity.

Each (model, fold) pair trains in its own subprocess via ProcessPoolExecutor
rather than in-process. Two independent reasons for that, not just one:

1. Isolation: sklearn/xgboost (OpenMP-threaded) and PyTorch each bundle their
   own OpenMP runtime. Loading both into one process reliably deadlocks on
   macOS (reproduced during development -- xgboost.fit() completes fine,
   then the LSTM's torch call hangs indefinitely with no exception raised).
   A subprocess per model sidesteps this rather than trying to out-tune
   thread-pool sizes across libraries we don't control.
2. Blast radius: one model failing to converge (or a Prophet/cmdstan crash)
   shouldn't take the whole benchmarking job down with it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.ml.cross_validation import Fold, rolling_splits
from app.ml.metrics import compute_all_metrics, seasonal_naive_total_scale
from app.ml.models.registry import get_model

DAILY_HISTORY_MODELS = {"prophet", "pytorch_lstm", "seasonal_naive", "moving_average"}
BASELINE_MODELS = {"seasonal_naive", "moving_average"}
MASE_SEASON = 7


@dataclass
class ModelBenchResult:
    model_name: str
    fold_metrics: list[dict[str, float]] = field(default_factory=list)
    # signed (predicted - actual) residuals, in target-column units (i.e. total
    # demand over `horizon` days, not a per-day figure) -- accumulated across
    # every fold's every test point, for app.inventory to derive a genuine
    # forecast-error sigma_d rather than the spread of the predictions
    # themselves (see routes/inventory.py's residual_std usage).
    residuals: list[float] = field(default_factory=list)
    error: str | None = None

    @property
    def mean_metrics(self) -> dict[str, float | None]:
        """Each metric across folds, independently: a metric that is None on
        one fold (MASE or MAPE can be) is left out of its own average only.
        RMSE is pooled (root of the mean square) -- with one total per fold, a
        plain mean of per-fold RMSEs would just be the MAE again.
        """
        if not self.fold_metrics:
            return {}
        keys = self.fold_metrics[0].keys()
        result: dict[str, float | None] = {}
        for k in keys:
            values = [m[k] for m in self.fold_metrics if m.get(k) is not None]
            if not values:
                result[k] = None
            elif k == "rmse":
                result[k] = float(np.sqrt(np.mean(np.square(values))))
            else:
                result[k] = float(np.mean(values))
        return result


def predict_fold_total(
    model_name: str, fold: Fold, feature_columns: list[str], target_column: str, hyperparameters: dict
) -> float:
    """Fits on what was known at the fold's origin and predicts its test window's total."""
    model = get_model(model_name, **hyperparameters)
    if model_name in DAILY_HISTORY_MODELS:
        model.fit(fold.history, fold.history["quantity_sold"])
        return float(np.sum(model.predict(fold.test)))
    model.fit(fold.train[feature_columns], fold.train[target_column])
    return float(model.predict(fold.history[feature_columns].iloc[[-1]])[0])


def _train_and_evaluate_fold(
    model_name: str,
    feature_columns: list[str],
    target_column: str,
    fold: Fold,
    hyperparameters: dict,
    horizon: int,
) -> dict:
    """Runs in a worker subprocess -- must be a module-level function to be picklable."""
    try:
        predicted = predict_fold_total(model_name, fold, feature_columns, target_column, hyperparameters)
        if not np.isfinite(predicted):
            raise ValueError("model produced a non-finite prediction")
        actual = float(fold.test["quantity_sold"].sum())
        scale = seasonal_naive_total_scale(
            fold.history["quantity_sold"].to_numpy(dtype=float), horizon, season=MASE_SEASON
        )
        metrics = compute_all_metrics(np.array([actual]), np.array([predicted]), mase_scale=scale)
        return {"ok": True, "metrics": metrics, "residuals": [predicted - actual]}
    except Exception as exc:  # surfaced to the caller as a per-fold failure, not a crash
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def benchmark_models(
    df: pd.DataFrame,
    model_names: list[str],
    feature_columns: list[str],
    target_column: str,
    horizon: int = 7,
    min_train_size: int = 30,
    hyperparameters: dict[str, dict] | None = None,
    max_workers: int = 4,
) -> list[ModelBenchResult]:
    """`df` must carry `target_column` (app.ml.targets). Its trailing rows, which
    have no complete target yet, should be left in: folds never train on them,
    but their actual demand is what the latest folds are scored against.

    BASELINE_MODELS run regardless of `model_names`.
    """
    hyperparameters = hyperparameters or {}
    model_names = list(dict.fromkeys(list(model_names) + [m for m in sorted(BASELINE_MODELS) if m not in model_names]))
    folds = rolling_splits(df, horizon=horizon, min_train_size=min_train_size)
    if not folds:
        raise ValueError(
            f"Not enough history for horizon={horizon}, min_train_size={min_train_size} "
            f"(have {len(df)} rows)"
        )

    results = {name: ModelBenchResult(model_name=name) for name in model_names}

    # max_tasks_per_child=1 forces a fresh process per fold rather than reusing
    # pooled workers across models. Without it, a worker that already loaded
    # xgboost's OpenMP runtime can get recycled for a pytorch_lstm task and
    # reproduce the exact same-process deadlock this pool exists to avoid.
    def task_args(name: str, fold: Fold) -> tuple:
        return (name, feature_columns, target_column, fold, hyperparameters.get(name, {}), horizon)

    def record(name: str, outcome: dict) -> None:
        if outcome["ok"]:
            results[name].fold_metrics.append(outcome["metrics"])
            results[name].residuals.extend(outcome["residuals"])
        else:
            results[name].error = outcome["error"]

    # One child dying outright (segfault, OOM kill) breaks the whole pool and
    # fails every task still queued in it, so those get retried one at a time
    # in a pool of their own -- only the task that really crashes is lost.
    broken: list[tuple[str, Fold]] = []
    with ProcessPoolExecutor(max_workers=max_workers, max_tasks_per_child=1) as executor:
        pending = {}
        for name in model_names:
            for fold in folds:
                try:
                    pending[executor.submit(_train_and_evaluate_fold, *task_args(name, fold))] = (name, fold)
                except BrokenProcessPool:
                    broken.append((name, fold))

        for future in as_completed(pending):
            name, fold = pending[future]
            try:
                record(name, future.result())
            except BrokenProcessPool:
                broken.append((name, fold))

    for name, fold in broken:
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as executor:
            try:
                outcome = executor.submit(_train_and_evaluate_fold, *task_args(name, fold)).result()
            except BrokenProcessPool:
                outcome = {"ok": False, "error": "training process crashed"}
        record(name, outcome)

    return list(results.values())


def pick_best_model(results: list[ModelBenchResult], metric: str = "rmse") -> ModelBenchResult | None:
    """Lowest error wins, among the models that completed the most folds -- one
    that only survived a few isn't comparable with those that ran them all."""
    most_folds = max((len(r.fold_metrics) for r in results), default=0)
    if most_folds == 0:
        return None
    return min((r for r in results if len(r.fold_metrics) == most_folds), key=lambda r: r.mean_metrics[metric])


def residual_sigma(residuals: list[float], horizon: int) -> float | None:
    """Per-day forecast-error sigma for safety stock, from horizon-total residuals.

    Root mean square rather than standard deviation: subtracting the mean would
    hide a consistent bias, and a model that always under-forecasts by 30 units
    needs buffer stock for exactly that. Dividing by sqrt(horizon) assumes
    independent daily errors; safety_stock applies its own sqrt(lead time).
    """
    if len(residuals) < 2:
        return None
    return float(np.sqrt(np.mean(np.square(residuals))) / np.sqrt(horizon))
