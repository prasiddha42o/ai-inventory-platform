import numpy as np
import pandas as pd

from app.ml.models.base import ForecastModel


class SeasonalNaiveModel(ForecastModel):
    """Baseline: day t's forecast is whatever actually happened `season` days earlier.

    This is also the yardstick every other model is judged against (MASE
    scales error by this model's training-fold error -- app.ml.metrics), so
    it always runs alongside whatever candidate models a job selects
    (app.ml.bench.BASELINE_MODELS), not just when a caller asks for it.
    """

    name = "seasonal_naive"
    architecture_type = "baseline"

    def __init__(self, season: int = 7, **hyperparameters):
        super().__init__(**hyperparameters)
        self.season = season
        self._buffer: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveModel":
        series = y.to_numpy(dtype=float)
        if len(series) < self.season:
            raise ValueError(f"Need at least {self.season} observations for seasonal_naive, got {len(series)}")
        self._buffer = series[-self.season :].copy()
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Repeats the last `season` training days, cyclically, for len(X) steps.

        For horizon <= season (the common case) this is exactly "day t ==
        day t-season" with no approximation. Beyond `season` steps the cycle
        wraps and starts reusing its own earlier output within the same
        prediction call, same as any naive seasonal forecast extended past
        one full season.
        """
        if self._buffer is None:
            raise RuntimeError("Model must be fit before predict")

        horizon = len(X)
        buffer = list(self._buffer)
        preds = []
        for _ in range(horizon):
            next_val = buffer.pop(0)
            preds.append(next_val)
            buffer.append(next_val)
        return np.clip(np.array(preds), a_min=0, a_max=None)
