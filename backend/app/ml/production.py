"""The winner's tuning, final fit, and forecast, run in a process of its own.

app.ml.bench isolates every benchmark fold in a subprocess because xgboost and
PyTorch deadlock when both are loaded into one process. The production fit
needs the same treatment: a job spans many products, and one whose winner is
xgboost followed by one whose winner is the LSTM would otherwise load both
into the long-lived worker.

The fitted model never crosses the process boundary -- the child saves the
artifact itself and returns plain numbers.
"""
from __future__ import annotations

import multiprocessing
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.features.future_frame import build_forecast_origin_row
from app.ml.artifacts import fit_artifact, save_artifact
from app.ml.bench import DAILY_HISTORY_MODELS
from app.ml.targets import add_horizon_target
from app.ml.tuning import recent_folds, tune_hyperparameters


@dataclass
class ProductionForecast:
    """One entry per day of the horizon, starting the day after the origin."""

    daily: list[float]
    # None means "no interval available", not zero-width
    lower: list[float] | None = None
    upper: list[float] | None = None
    tuned_hyperparameters: dict = field(default_factory=dict)


def residual_interval(daily: list[float], residuals: list[float]) -> tuple[list[float], list[float]] | None:
    """Empirical 90% interval from CV residuals (predicted - actual, on the
    horizon total), shared equally across the horizon's days.

    actual = predicted - residual, so the 95th residual percentile gives the
    lower bound and the 5th the upper. Bounds are widened to include the point
    forecast: a consistently biased model's raw interval can exclude it.
    """
    if len(residuals) < 2:
        return None
    horizon = len(daily)
    over, under = np.percentile(residuals, [95, 5])
    lower = [max(0.0, min(p, p - float(over) / horizon)) for p in daily]
    upper = [max(p, p - float(under) / horizon) for p in daily]
    return lower, upper


def fit_and_forecast(
    model_name: str,
    featured: pd.DataFrame,
    target_frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    horizon: int,
    min_train_size: int,
    residuals: list[float],
    job_id: uuid.UUID,
    product_id: uuid.UUID,
) -> ProductionForecast:
    """Runs in the child process; call it through run_isolated."""
    folds = recent_folds(
        add_horizon_target(featured, horizon), horizon=horizon, min_train_size=min_train_size
    )
    tuned = tune_hyperparameters(model_name, folds, feature_columns, target_column)

    interval: tuple[list[float], list[float]] | None = None

    if model_name in DAILY_HISTORY_MODELS:
        artifact = fit_artifact(model_name, featured, featured["quantity_sold"], feature_columns, tuned)
        origin = pd.Timestamp(featured["record_date"].iloc[-1])
        future = pd.DataFrame(
            {"record_date": pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")}
        )
        daily = [float(v) for v in artifact.predict(future)]

        if model_name == "prophet":
            native = artifact.estimator.predict_with_intervals(future)
            interval = (
                [min(p, max(0.0, float(v))) for p, v in zip(daily, native["yhat_lower"])],
                [max(p, float(v)) for p, v in zip(daily, native["yhat_upper"])],
            )
    else:
        # target_frame, not featured: only its rows have a complete target
        artifact = fit_artifact(model_name, target_frame, target_frame[target_column], feature_columns, tuned)
        total = float(artifact.predict(build_forecast_origin_row(featured, feature_columns))[0])
        daily = [total / horizon] * horizon

    if interval is None:
        interval = residual_interval(daily, residuals)

    save_artifact(artifact, job_id, product_id)

    lower, upper = interval if interval else (None, None)
    return ProductionForecast(daily=daily, lower=lower, upper=upper, tuned_hyperparameters=tuned)


def run_isolated(**kwargs) -> ProductionForecast:
    """fit_and_forecast in a fresh spawned process."""
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        return executor.submit(fit_and_forecast, **kwargs).result()
