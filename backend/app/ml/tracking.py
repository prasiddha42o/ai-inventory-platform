"""Thin MLflow wrapper so the training task doesn't need to know MLflow's API directly.

Import is deferred (inside the functions, not module scope) for the same
reason as the model wrappers: keep app.ml.bench importable even in contexts
where MLflow isn't installed/reachable (e.g. quick unit tests), and avoid
paying its import cost when a run doesn't actually need it.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from app.core.config import settings

EXPERIMENT_NAME = "inventory-demand-forecasting"


@contextmanager
def mlflow_run(run_name: str, tags: dict | None = None):
    # mlflow's defaults retry an unreachable server for minutes; tracking is
    # best-effort, so give up quickly instead of stalling the training job
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        yield run


def log_model_result(model_name: str, hyperparameters: dict, metrics: dict[str, float | None]) -> None:
    """Logs one candidate model's hyperparameters + CV metrics as a nested MLflow run."""
    import mlflow

    with mlflow.start_run(run_name=model_name, nested=True):
        mlflow.log_param("model_name", model_name)
        mlflow.log_params({f"hp_{k}": v for k, v in hyperparameters.items()})
        # mase is None when it couldn't be computed; mlflow rejects that
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})


def log_job_summary(job_id: str, best_model: str | None, per_product_summaries: dict) -> None:
    import mlflow

    mlflow.log_param("job_id", job_id)
    mlflow.log_param("best_model_name", best_model or "none")
    mlflow.log_metric("products_forecasted", len(per_product_summaries))
