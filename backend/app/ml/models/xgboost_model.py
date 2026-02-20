import numpy as np
import pandas as pd

from app.ml.models.base import ForecastModel


class XGBoostModel(ForecastModel):
    """Gradient-boosted trees -- the high-accuracy benchmark for tabular time-series + promo features.

    xgboost is imported lazily (inside __init__, not at module scope). Its
    wheel bundles its own OpenMP runtime, which on macOS can crash the
    process if another OpenMP-bundling library (e.g. torch, for the LSTM
    model) has already loaded a different copy into the same process. Both
    the LSTM and Prophet wrappers follow this same deferred-import pattern
    so the registry can list every model without eagerly loading every
    backing library.
    """

    name = "xgboost"
    architecture_type = "gradient_tree_boosting"

    def __init__(
        self,
        n_estimators: int = 400,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        n_jobs: int = 4,
        **hyperparameters,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            **hyperparameters,
        )
        import xgboost as xgb

        # n_jobs bounded rather than -1 -- see RandomForestModel for why: unbounded
        # thread pools from multiple libraries in one worker process can deadlock
        # rather than crash, which is easy to miss without a combined smoke test.
        self._model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=n_jobs,
            **hyperparameters,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostModel":
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(preds, a_min=0, a_max=None)

    def feature_importances(self, feature_names: list[str]) -> dict[str, float]:
        return dict(zip(feature_names, self._model.feature_importances_.tolist()))
