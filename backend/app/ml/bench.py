"""Benchmarks candidate models against rolling CV folds and picks a winner.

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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.ml.cross_validation import rolling_splits
from app.ml.metrics import compute_all_metrics
from app.ml.models.registry import get_model


@dataclass
class ModelBenchResult:
    model_name: str
    fold_metrics: list[dict[str, float]] = field(default_factory=list)
    error: str | None = None

    @property
    def mean_metrics(self) -> dict[str, float]:
        if not self.fold_metrics:
            return {}
        keys = self.fold_metrics[0].keys()
        return {k: float(np.mean([m[k] for m in self.fold_metrics])) for k in keys}


def _train_and_evaluate_fold(
    model_name: str,
    feature_columns: list[str],
    target_column: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hyperparameters: dict,
) -> dict:
    """Runs in a worker subprocess -- must be a module-level function to be picklable."""
    try:
        model = get_model(model_name, **hyperparameters)

        if model_name in ("prophet", "pytorch_lstm"):
            # these two consume record_date + target directly rather than a flat feature matrix
            X_train, y_train = train_df, train_df[target_column]
            X_test = test_df
        else:
            X_train, y_train = train_df[feature_columns], train_df[target_column]
            X_test = test_df[feature_columns]

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = compute_all_metrics(test_df[target_column].to_numpy(dtype=float), np.asarray(preds, dtype=float))
        return {"ok": True, "metrics": metrics}
    except Exception as exc:  # surfaced to the caller as a per-fold failure, not a crash
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def benchmark_models(
    df: pd.DataFrame,
    model_names: list[str],
    feature_columns: list[str],
    target_column: str = "quantity_sold",
    horizon: int = 7,
    min_train_size: int = 30,
    hyperparameters: dict[str, dict] | None = None,
    max_workers: int = 4,
) -> list[ModelBenchResult]:
    hyperparameters = hyperparameters or {}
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
    with ProcessPoolExecutor(max_workers=max_workers, max_tasks_per_child=1) as executor:
        future_to_key = {
            executor.submit(
                _train_and_evaluate_fold,
                name,
                feature_columns,
                target_column,
                fold.train,
                fold.test,
                hyperparameters.get(name, {}),
            ): (name, fold.fold_index)
            for name in model_names
            for fold in folds
        }

        for future in as_completed(future_to_key):
            name, _fold_index = future_to_key[future]
            outcome = future.result()
            if outcome["ok"]:
                results[name].fold_metrics.append(outcome["metrics"])
            else:
                results[name].error = outcome["error"]

    return list(results.values())


def pick_best_model(results: list[ModelBenchResult], metric: str = "rmse") -> ModelBenchResult | None:
    """Lowest mean error wins; models that produced zero successful folds are excluded."""
    candidates = [r for r in results if r.fold_metrics]
    if not candidates:
        return None
    return min(candidates, key=lambda r: r.mean_metrics[metric])
