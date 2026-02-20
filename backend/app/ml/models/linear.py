import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.ml.models.base import ForecastModel


class LinearRegressionModel(ForecastModel):
    """Statistical baseline: linear trend + a low-complexity sanity check."""

    name = "linear_regression"
    architecture_type = "statistical_baseline"

    def __init__(self, **hyperparameters):
        super().__init__(**hyperparameters)
        self._model = LinearRegression(**hyperparameters)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionModel":
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(preds, a_min=0, a_max=None)  # demand can't be negative
