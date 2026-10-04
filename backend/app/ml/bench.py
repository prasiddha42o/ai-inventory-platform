"""Benchmarks candidate models against rolling CV folds and picks a winner.

Every model is scored on the same thing: total demand over the next
`horizon` days from a forecast origin (app.ml.targets.add_horizon_target),
not a same-day value. Tree/linear models predict that directly from a single
row's origin-day features. Prophet, LSTM, and the two baselines
(seasonal_naive, moving_average) don't take a feature matrix at all --
they're fit on the raw daily history and asked to forecast `horizon`
individual days, which are then summed into one number so their score is on
the same scale as everyone else's, even though the *shape* of what they're
evaluated on (H day-level predictions summed, vs. one direct H-day
prediction) necessarily differs by model family.

BASELINE_MODELS always run alongside whatever candidate models a caller
selects, whether or not they were asked for -- they're not optional
comparison points. seasonal_naive is also what every model's MASE is scaled
against (app.ml.metrics.seasonal_naive_scale), so it always needs to have
actually run against the same folds, not just be available in the registry.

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
from app.ml.metrics import compute_all_metrics, seasonal_naive_scale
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
        """Averages each metric across folds, independently -- MASE can be
        None on a fold whose training window had no usable seasonal-naive
        scale (see seasonal_naive_scale) even when every other metric that
        fold produced is fine, so it's excluded from its own average rather
        than poisoning it or the whole row.
        """
        if not self.fold_metrics:
            return {}
        keys = self.fold_metrics[0].keys()
        result: dict[str, float | None] = {}
        for k in keys:
            values = [m[k] for m in self.fold_metrics if m.get(k) is not None]
            result[k] = float(np.mean(values)) if values else None
        return result


def _train_and_evaluate_fold(
    model_name: str,
    feature_columns: list[str],
    target_column: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hyperparameters: dict,
    horizon: int,
) -> dict:
    """Runs in a worker subprocess -- must be a module-level function to be picklable."""
    try:
        model = get_model(model_name, **hyperparameters)

        # MASE's scale is a per-day figure (mean |y[t] - y[t-season]| on the
        # training fold); every model here is scored on an H-day-cumulative
        # total, so the scale is stretched by `horizon` to stay in the same
        # units as the MAE it's dividing -- otherwise a horizon-cumulative
        # error would be compared against a single day's typical error and
        # every model would look far worse than it is.
        daily_scale = seasonal_naive_scale(train_df["quantity_sold"].to_numpy(dtype=float), season=MASE_SEASON)
        mase_scale = daily_scale * horizon if daily_scale is not None else None

        if model_name in DAILY_HISTORY_MODELS:
            # Fit on daily quantity_sold (their native mode), predict one
            # value per test-block day, then sum into a single H-day total
            # so it's comparable to the direct-target models' one prediction.
            model.fit(train_df, train_df["quantity_sold"])
            daily_preds = model.predict(test_df)
            pred_total = float(np.sum(daily_preds))
            true_total = float(test_df["quantity_sold"].sum())
            metrics = compute_all_metrics(np.array([true_total]), np.array([pred_total]), mase_scale=mase_scale)
            residuals = [pred_total - true_total]
        else:
            X_train, y_train = train_df[feature_columns], train_df[target_column]
            X_test = test_df[feature_columns]
            model.fit(X_train, y_train)
            preds = np.asarray(model.predict(X_test), dtype=float)
            true_values = test_df[target_column].to_numpy(dtype=float)
            metrics = compute_all_metrics(true_values, preds, mase_scale=mase_scale)
            residuals = (preds - true_values).tolist()

        return {"ok": True, "metrics": metrics, "residuals": residuals}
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
    """`df` must already carry `target_column` (see app.ml.targets) and have
    had its trailing NaN-target rows dropped -- this function doesn't build
    the target itself, since Prophet/LSTM need the raw daily frame *and* the
    same fold boundaries as everyone else, and building it twice invites the
    two paths drifting apart.

    `model_names` is unioned with BASELINE_MODELS regardless of what a
    caller passed in -- seasonal_naive/moving_average always run, since
    seasonal_naive is also the yardstick every model's MASE gets scaled
    against, not just an optional extra comparison row.
    """
    hyperparameters = hyperparameters or {}
    model_names = list(dict.fromkeys(list(model_names) + [m for m in BASELINE_MODELS if m not in model_names]))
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
        return (name, feature_columns, target_column, fold.train, fold.test, hyperparameters.get(name, {}), horizon)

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
    """Lowest mean error wins; models that produced zero successful folds are excluded."""
    candidates = [r for r in results if r.fold_metrics]
    if not candidates:
        return None
    return min(candidates, key=lambda r: r.mean_metrics[metric])
