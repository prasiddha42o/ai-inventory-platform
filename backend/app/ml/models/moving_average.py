import numpy as np
import pandas as pd

from app.ml.models.base import ForecastModel


class MovingAverageModel(ForecastModel):
    """Baseline: forecasts a flat line at the mean of the last `window` training days.

    Deliberately the simplest possible model with a state at all -- no trend,
    no seasonality, one number repeated for the whole horizon. Runs alongside
    every benchmark (app.ml.bench.BASELINE_MODELS) as a floor: any candidate
    model that can't beat "the recent average, unchanged" isn't earning its
    complexity.
    """

    name = "moving_average"
    architecture_type = "baseline"

    def __init__(self, window: int = 7, **hyperparameters):
        super().__init__(**hyperparameters)
        self.window = window
        self._level: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MovingAverageModel":
        series = y.to_numpy(dtype=float)
        if len(series) == 0:
            raise ValueError("Need at least 1 observation for moving_average")
        window = min(self.window, len(series))
        self._level = float(series[-window:].mean())
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._level is None:
            raise RuntimeError("Model must be fit before predict")
        return np.clip(np.full(len(X), self._level), a_min=0, a_max=None)
