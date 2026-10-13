import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from app.ml.models.base import ForecastModel


class RandomForestModel(ForecastModel):
    """Ensemble bagging baseline -- captures non-linear interactions without much overfitting risk."""

    name = "random_forest"
    architecture_type = "ensemble_bagging"

    def __init__(self, n_estimators: int = 300, max_depth: int | None = 8, n_jobs: int = 1, **hyperparameters):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, **hyperparameters)
        # One thread: a product's history is a few hundred rows, where threads cost
        # more than they save, and app.ml.bench already runs a process per core.
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=n_jobs,
            **hyperparameters,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestModel":
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(preds, a_min=0, a_max=None)
