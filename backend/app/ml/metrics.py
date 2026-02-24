"""Forecast accuracy metrics shared by the CV loop, training job summaries, and tests."""
from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Mean Absolute Percentage Error, as a 0-100 percentage.

    Zero-demand days would otherwise blow this up to infinity, so the
    denominator is floored at `epsilon`.
    """
    denom = np.clip(np.abs(y_true), a_min=epsilon, a_max=None)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Symmetric MAPE -- bounded [0, 200], more forgiving near-zero than plain MAPE."""
    denom = np.clip((np.abs(y_true) + np.abs(y_pred)) / 2, a_min=epsilon, a_max=None)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }
