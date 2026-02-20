import numpy as np
import pandas as pd

from app.ml.models.base import ForecastModel


class ProphetModel(ForecastModel):
    """Additive decomposition model -- strong at weekly/annual seasonality and holiday spikes.

    Prophet has its own `ds`/`y` calling convention rather than sklearn's X/y,
    so this wrapper expects X to carry a `record_date` column (used as `ds`)
    plus any of Prophet's supported extra regressors, and y as the target.
    """

    name = "prophet"
    architecture_type = "additive_decomposition"

    def __init__(self, extra_regressors: list[str] | None = None, **hyperparameters):
        super().__init__(**hyperparameters)
        self._extra_regressors = extra_regressors or []
        self._hyperparameters = hyperparameters
        self._model = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ProphetModel":
        from prophet import Prophet  # deferred import: heavy dependency, only paid for when used

        self._model = Prophet(**self._hyperparameters)
        for regressor in self._extra_regressors:
            if regressor in X.columns:
                self._model.add_regressor(regressor)

        train_df = pd.DataFrame({"ds": pd.to_datetime(X["record_date"]), "y": y.values})
        for regressor in self._extra_regressors:
            if regressor in X.columns:
                train_df[regressor] = X[regressor].values

        self._model.fit(train_df)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        future = pd.DataFrame({"ds": pd.to_datetime(X["record_date"])})
        for regressor in self._extra_regressors:
            if regressor in X.columns:
                future[regressor] = X[regressor].values

        forecast = self._model.predict(future)
        return np.clip(forecast["yhat"].to_numpy(), a_min=0, a_max=None)

    def predict_with_intervals(self, X: pd.DataFrame) -> pd.DataFrame:
        """Returns yhat plus Prophet's native confidence interval columns."""
        future = pd.DataFrame({"ds": pd.to_datetime(X["record_date"])})
        for regressor in self._extra_regressors:
            if regressor in X.columns:
                future[regressor] = X[regressor].values

        forecast = self._model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
