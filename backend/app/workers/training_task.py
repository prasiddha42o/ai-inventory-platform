"""Celery task that runs a full benchmarking job for one training_jobs row.

Flow: load the workspace's sales history -> build features per product ->
benchmark the requested candidate models via rolling CV -> persist the
winning model's forecast + a metrics summary back onto the job row.

Every model is scored on one number per product: cumulative demand over the
next `horizon` days (app.ml.targets). Models that forecast day by day
(app.ml.bench.DAILY_HISTORY_MODELS) keep their daily shape in ForecastResult;
the direct-total models' single number is spread evenly across the horizon.
That's a display-only simplification -- app.inventory only reads the rows
back through sum()/mean().

Tuning, the final fit and the forecast run in a subprocess, which also saves
the fitted artifact: see app.ml.production.
"""
from __future__ import annotations

import logging
import statistics
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from math import sqrt

import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.features.pipeline import build_feature_matrix
from app.ml.bench import benchmark_models, pick_best_model
from app.ml.data_loading import NON_FEATURE_COLUMNS, load_sales_frame
from app.ml.production import run_isolated
from app.ml.targets import add_horizon_target, horizon_target_column
from app.ml.tracking import log_job_summary, log_model_result
from app.models.forecast_result import ForecastResult
from app.models.product import Product
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def _try(fn, *args, **kwargs) -> None:
    """Best-effort call for MLflow logging: a tracking server outage shouldn't fail a training job."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("MLflow logging call failed (job continues): %s", exc)


@contextmanager
def _optional_mlflow_run(run_name: str, tags: dict):
    """Yields whether a run was started. Only *starting* the run is optional:
    an exception from the body must propagate untouched."""
    from app.ml.tracking import mlflow_run

    run = mlflow_run(run_name=run_name, tags=tags)
    try:
        run.__enter__()
    except Exception as exc:
        logger.warning("Could not start MLflow run (job continues without tracking): %s", exc)
        yield False
        return

    try:
        yield True
    except BaseException as exc:
        _try(run.__exit__, type(exc), exc, exc.__traceback__)
        raise
    else:
        _try(run.__exit__, None, None, None)


def _most_common_model(per_product_summaries: dict) -> str | None:
    """The job-level `best_model_name` summarizes across products: whichever model
    won for the most SKUs, since a single job can span many products that each
    pick a different winner."""
    if not per_product_summaries:
        return None
    counts: dict[str, int] = {}
    for summary in per_product_summaries.values():
        counts[summary["best_model"]] = counts.get(summary["best_model"], 0) + 1
    return max(counts, key=counts.get)


class _SkipProduct(Exception):
    """This product can't be forecast (message says why); the rest of the job goes on."""


def _forecast_product(
    db: Session, job: TrainingJob, product: Product, horizon: int, min_train_size: int, tracking: bool
) -> tuple[dict, list[ForecastResult]]:
    raw = load_sales_frame(db, product.id)
    if len(raw) < min_train_size + horizon:
        raise _SkipProduct(f"needs at least {min_train_size + horizon} days of sales, has {len(raw)}")

    # Keeps every row with valid features, including the most recent one --
    # that row is the forecast origin and has no target yet. target_frame is
    # the shorter view used for training/CV: its trailing `horizon` rows lack
    # a complete future window and are dropped.
    featured = build_feature_matrix(raw).dropna()
    feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
    if len(featured) < min_train_size + horizon:
        raise _SkipProduct(
            f"only {len(featured)} of {len(raw)} days have complete features, needs {min_train_size + horizon}"
        )

    target_col = horizon_target_column(horizon)
    target_frame = add_horizon_target(featured, horizon).dropna(subset=[target_col])

    results = benchmark_models(
        target_frame,
        model_names=list(job.selected_models),
        feature_columns=feature_columns,
        target_column=target_col,
        horizon=horizon,
        min_train_size=min_train_size,
    )
    best = pick_best_model(results)
    if best is None:
        errors = "; ".join(f"{r.model_name}: {r.error}" for r in results if r.error)
        raise _SkipProduct(f"every model failed ({errors})")

    if tracking:
        for result in results:
            if result.fold_metrics:
                _try(log_model_result, result.model_name, {}, result.mean_metrics)

    # residuals are signed errors on the *horizon-cumulative* target; dividing
    # by sqrt(horizon) converts that into a per-day sigma_d under an
    # i.i.d.-daily-error assumption, since safety_stock applies its own
    # sqrt(lead_time_days) scaling.
    residual_std = statistics.pstdev(best.residuals) / sqrt(horizon) if len(best.residuals) > 1 else None

    forecast = run_isolated(
        model_name=best.model_name,
        featured=featured,
        target_frame=target_frame,
        feature_columns=feature_columns,
        target_column=target_col,
        horizon=horizon,
        min_train_size=min_train_size,
        residuals=best.residuals,
        job_id=job.id,
        product_id=product.id,
    )

    summary = {
        "best_model": best.model_name,
        "metrics": best.mean_metrics,
        "residual_std": residual_std,
        "tuned_hyperparameters": forecast.tuned_hyperparameters,
        # every candidate (incl. the always-on baselines), not just the winner
        "leaderboard": [
            {"model_name": r.model_name, "metrics": r.mean_metrics, "folds": len(r.fold_metrics)}
            for r in results
            if r.fold_metrics
        ],
    }

    origin = pd.Timestamp(featured["record_date"].iloc[-1])
    rows = [
        ForecastResult(
            job_id=job.id,
            product_id=product.id,
            forecast_date=(origin + pd.Timedelta(days=i + 1)).date(),
            predicted_quantity=round(quantity, 2),
            confidence_lower=round(forecast.lower[i], 2) if forecast.lower else None,
            confidence_upper=round(forecast.upper[i], 2) if forecast.upper else None,
            model_used=best.model_name,
        )
        for i, quantity in enumerate(forecast.daily)
    ]
    return summary, rows


# ignore_result: outcomes live on the job row, and nothing reads the Celery
# result -- keeping it would make enqueueing also wait on the result backend
@celery_app.task(name="workers.run_training_job", bind=True, ignore_result=True)
def run_training_job(self, job_id: str, horizon: int = 7, min_train_size: int = 30) -> dict:
    db = SessionLocal()
    try:
        job = db.get(TrainingJob, uuid.UUID(job_id))
        if job is None:
            return {"ok": False, "error": "job not found"}

        job.status = TrainingJobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        products = db.scalars(select(Product).where(Product.user_id == job.user_id)).all()
        per_product_summaries: dict[str, dict] = {}
        skipped: list[str] = []

        with _optional_mlflow_run(run_name=f"job-{job_id}", tags={"user_id": str(job.user_id)}) as tracking:
            for product in products:
                try:
                    summary, rows = _forecast_product(db, job, product, horizon, min_train_size, tracking)
                except _SkipProduct as exc:
                    skipped.append(f"{product.sku}: {exc}")
                    continue
                except SQLAlchemyError:
                    raise  # the session is unusable; fail the job rather than limp on
                except Exception as exc:
                    logger.exception("Forecasting %s failed (job %s)", product.sku, job_id)
                    skipped.append(f"{product.sku}: {type(exc).__name__}: {exc}")
                    continue
                per_product_summaries[str(product.id)] = summary
                db.add_all(rows)

            best_model_name = _most_common_model(per_product_summaries)
            if tracking:
                _try(log_job_summary, job_id, best_model_name, per_product_summaries)

        # A job that forecast nothing didn't succeed. One that forecast some
        # products did, but still says which it left out and why.
        job.status = TrainingJobStatus.COMPLETED if per_product_summaries else TrainingJobStatus.FAILED
        job.completed_at = datetime.now(timezone.utc)
        job.metrics_summary = per_product_summaries
        job.best_model_name = best_model_name
        if not products:
            job.error_message = "No products to forecast"
        elif skipped:
            job.error_message = "Skipped -- " + "; ".join(skipped)
        db.commit()

        return {"ok": bool(per_product_summaries), "products_forecasted": len(per_product_summaries)}

    except Exception as exc:
        db.rollback()
        job = db.get(TrainingJob, uuid.UUID(job_id))
        if job is not None:
            job.status = TrainingJobStatus.FAILED
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        raise
    finally:
        db.close()
