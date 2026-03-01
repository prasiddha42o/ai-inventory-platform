"""Common interface every candidate forecasting model implements.

Keeping this thin and sklearn-shaped (fit/predict on a feature DataFrame +
target Series) lets the benchmarking loop in app.ml.bench treat Linear
Regression, XGBoost, Prophet, and the LSTM identically, even though their
underlying libraries have nothing in common.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import pandas as pd


class ForecastModel(ABC):
    """Base class for a single candidate demand-forecasting model."""

    name: ClassVar[str]
    architecture_type: ClassVar[str] = "unspecified"

    def __init__(self, **hyperparameters):
        self.hyperparameters = hyperparameters
        self._is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ForecastModel":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def native_model(self):
        """The underlying library estimator (sklearn/xgboost/...), for tools like SHAP
        that need to introspect it directly rather than going through fit/predict."""
        return getattr(self, "_model", None)
