"""Maps a user-facing model name to its implementation class.

New candidate models register themselves here so the training job endpoint
can accept `selected_models: ["linear_regression", "xgboost", ...]` without
the caller needing to know about the underlying library.
"""
from __future__ import annotations

from app.ml.models.base import ForecastModel
from app.ml.models.linear import LinearRegressionModel
from app.ml.models.lstm_model import LSTMModel
from app.ml.models.moving_average import MovingAverageModel
from app.ml.models.prophet_model import ProphetModel
from app.ml.models.random_forest import RandomForestModel
from app.ml.models.seasonal_naive import SeasonalNaiveModel
from app.ml.models.xgboost_model import XGBoostModel

MODEL_REGISTRY: dict[str, type[ForecastModel]] = {
    LinearRegressionModel.name: LinearRegressionModel,
    RandomForestModel.name: RandomForestModel,
    XGBoostModel.name: XGBoostModel,
    ProphetModel.name: ProphetModel,
    LSTMModel.name: LSTMModel,
    SeasonalNaiveModel.name: SeasonalNaiveModel,
    MovingAverageModel.name: MovingAverageModel,
}


def get_model(name: str, **hyperparameters) -> ForecastModel:
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_REGISTRY[name](**hyperparameters)


def register_model(cls: type[ForecastModel]) -> type[ForecastModel]:
    """Decorator for adding a model class to the registry."""
    MODEL_REGISTRY[cls.name] = cls
    return cls
