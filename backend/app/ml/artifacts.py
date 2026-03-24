"""Persisted model artifacts: a fitted estimator plus everything it needs to
run inference again, saved as one bundle instead of being refit from scratch
on every request.

Before this, app.api.routes.predictions retrained a fresh model, in-process,
on every single ad-hoc prediction call. Correct, but wasteful -- and it fed
the row being predicted on straight into the model without ever imputing it
(only the *training* rows were dropna'd; app.api.routes.predictions' target
row never was), which several tabular models raise on outright for a
product whose history is too short to fill a long lag feature (e.g.
lag_90). A persisted SimpleImputer/StandardScaler, fit once alongside the
estimator, fixes both: no per-request refit, and a target row missing a
feature training data always had gets imputed instead of crashing the
request.

Only tabular models (not in app.ml.bench.DAILY_HISTORY_MODELS) get an
imputer/scaler -- Prophet/LSTM/the two baselines take the raw daily frame
directly and have nothing here to impute or scale.

Artifacts are pickled to disk under ARTIFACT_DIR, keyed by (job_id,
product_id). This is deliberately the simplest storage that works for a
single-process/single-machine deployment -- swapping in object storage
later is a config change to save_artifact/load_artifact, not a caller-facing
one.
"""
from __future__ import annotations

import pickle
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from app.ml.models.base import ForecastModel

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "model_artifacts"


@dataclass
class ModelArtifact:
    model_name: str
    estimator: ForecastModel
    imputer: SimpleImputer | None
    scaler: StandardScaler | None
    feature_columns: list[str]

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.imputer is None:
            return X
        values = self.imputer.transform(X[self.feature_columns])
        if self.scaler is not None:
            values = self.scaler.transform(values)
        return pd.DataFrame(values, columns=self.feature_columns, index=X.index)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(self._transform(X))


def fit_artifact(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    feature_columns: list[str],
    hyperparameters: dict | None = None,
) -> ModelArtifact:
    from app.ml.bench import DAILY_HISTORY_MODELS
    from app.ml.models.registry import get_model

    hyperparameters = hyperparameters or {}
    estimator = get_model(model_name, **hyperparameters)

    if model_name in DAILY_HISTORY_MODELS:
        # Raw daily-history models (Prophet/LSTM/baselines) take the whole
        # frame (record_date + quantity_sold), not an engineered feature
        # matrix -- nothing here for an imputer/scaler to act on.
        estimator.fit(X, y)
        return ModelArtifact(
            model_name=model_name, estimator=estimator, imputer=None, scaler=None, feature_columns=feature_columns
        )

    imputer = SimpleImputer(strategy="median").fit(X[feature_columns])
    scaler = StandardScaler().fit(imputer.transform(X[feature_columns]))
    scaled = pd.DataFrame(scaler.transform(imputer.transform(X[feature_columns])), columns=feature_columns, index=X.index)
    estimator.fit(scaled, y)
    return ModelArtifact(
        model_name=model_name, estimator=estimator, imputer=imputer, scaler=scaler, feature_columns=feature_columns
    )


def _artifact_path(job_id: uuid.UUID, product_id: uuid.UUID) -> Path:
    return ARTIFACT_DIR / f"{job_id}_{product_id}.pkl"


def save_artifact(artifact: ModelArtifact, job_id: uuid.UUID, product_id: uuid.UUID) -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = _artifact_path(job_id, product_id)
    with open(path, "wb") as f:
        pickle.dump(artifact, f)
    return path


def load_artifact(job_id: uuid.UUID, product_id: uuid.UUID) -> ModelArtifact | None:
    """None if this (job, product) never had an artifact saved -- callers
    fall back to their own from-scratch fit rather than treating this as an
    error, since not every job/product combination will have one (older
    jobs predate this feature, or the job failed before reaching this step).
    """
    path = _artifact_path(job_id, product_id)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
