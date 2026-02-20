import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from app.ml.models.base import ForecastModel


class RandomForestModel(ForecastModel):
    """Ensemble bagging baseline -- captures non-linear interactions without much overfitting risk."""

    name = "random_forest"
    architecture_type = "ensemble_bagging"

    def __init__(self, n_estimators: int = 300, max_depth: int | None = 8, n_jobs: int = 4, **hyperparameters):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, **hyperparameters)
        # n_jobs is intentionally bounded (not -1): the training worker benchmarks
        # several models back-to-back in one process, and letting each grab every
        # core causes thread-pool oversubscription against xgboost/torch's own
        # pools -- observed as a hang, not a crash, so it's easy to miss in testing.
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

    def feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        return dict(zip(feature_names, self._model.feature_importances_.tolist()))
