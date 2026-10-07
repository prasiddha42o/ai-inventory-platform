"""Forecast accuracy metrics shared by the CV loop, training job summaries, and tests."""
from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Mean Absolute Percentage Error, as a 0-100 percentage, over the points
    with nonzero actuals -- a percentage of zero is undefined, and flooring the
    denominator instead turns one idle period into an error of millions of
    percent. None when every actual is zero.
    """
    nonzero = y_true != 0
    if not nonzero.any():
        return None
    return float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Symmetric MAPE -- bounded [0, 200], more forgiving near-zero than plain MAPE."""
    denom = np.clip((np.abs(y_true) + np.abs(y_pred)) / 2, a_min=epsilon, a_max=None)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def seasonal_naive_scale(train_series: np.ndarray, season: int = 7) -> float | None:
    """MASE's scale: the mean absolute error a season-lagged naive forecast
    would have made on the *training* fold -- i.e. |y[t] - y[t-season]|
    averaged over every t the training data can supply one for. This is
    what every model's error gets compared against, so it has to come from
    the same training window a model actually saw, not the test fold it's
    being scored on.

    Returns None (not a 0/0 blow-up) when there isn't enough training data
    to compute even one seasonal difference, or when the training series is
    perfectly flat (every seasonal-naive error is 0 -- e.g. an idle SKU with
    zero sales throughout) and there is nothing to normalize against.
    """
    if len(train_series) <= season:
        return None
    errors = np.abs(train_series[season:] - train_series[:-season])
    if len(errors) == 0:
        return None
    scale = float(np.mean(errors))
    return scale if scale > 0 else None


def seasonal_naive_total_scale(train_series: np.ndarray, horizon: int, season: int = 7) -> float | None:
    """seasonal_naive_scale for models scored on a `horizon`-day total: the mean
    absolute error, over every origin in the training data, of predicting the
    next `horizon` days' total by repeating the last `season` days.

    Multiplying the one-day scale by `horizon` is not equivalent: daily errors
    largely cancel within a total, so that overstates the naive error and makes
    every model look like it beats the baseline.
    """
    n = len(train_series)
    if n < season + horizon:
        return None
    ahead = np.arange(horizon) % season
    errors = [
        abs(train_series[origin : origin + horizon].sum() - train_series[origin - season : origin][ahead].sum())
        for origin in range(season, n - horizon + 1)
    ]
    scale = float(np.mean(errors))
    return scale if scale > 0 else None


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: float | None) -> float | None:
    """Mean Absolute Scaled Error = MAE(y_true, y_pred) / scale.

    scale=1.0 means "exactly as accurate as a season-lagged naive forecast
    on the training data"; <1 beats it, >1 is worse. Returns None (never
    divides by zero) when `scale` is None or 0 -- see seasonal_naive_scale.
    """
    if scale is None or scale == 0:
        return None
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, mase_scale: float | None = None
) -> dict[str, float | None]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mase": mase(y_true, y_pred, mase_scale),
    }
