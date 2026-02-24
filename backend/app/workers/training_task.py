"""Celery task that runs a full benchmarking job for one training_jobs row.

Flow: load the workspace's sales history -> build features per product ->
benchmark the requested candidate models via rolling CV -> persist the
winning model's forecast + a metrics summary back onto the job row.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select

from app.db.session import SessionLocal
from app.features.pipeline import build_feature_matrix
from app.ml.bench import benchmark_models, pick_best_model
from app.ml.models.registry import get_model
from app.ml.tracking import log_job_summary, log_model_result
from app.models.forecast_result import ForecastResult
from app.models.product import Product
from app.models.sales_record import SalesRecord
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

NON_FEATURE_COLUMNS = {"record_date", "quantity_sold", "id", "product_id"}


def _try(fn, *args, **kwargs) -> None:
    """Best-effort call for MLflow logging: a tracking server outage shouldn't fail a training job."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("MLflow logging call failed (job continues): %s", exc)


@contextmanager
def _optional_mlflow_run(run_name: str, tags: dict):
    try:
        from app.ml.tracking import mlflow_run

        with mlflow_run(run_name=run_name, tags=tags):
            yield
    except Exception as exc:
        logger.warning("Could not start MLflow run (job continues without tracking): %s", exc)
        yield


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


def _load_sales_frame(db, product_id: uuid.UUID) -> pd.DataFrame:
    stmt = select(SalesRecord).where(SalesRecord.product_id == product_id).order_by(SalesRecord.record_date)
    records = db.scalars(stmt).all()
    return pd.DataFrame(
        [
            {
                "record_date": r.record_date,
                "quantity_sold": r.quantity_sold,
                "unit_price": float(r.unit_price),
                "is_promotion": r.is_promotion,
                "discount_percentage": float(r.discount_percentage or 0),
                "is_holiday": r.is_holiday,
                "weather_condition": r.weather_condition,
                "temperature_celsius": float(r.temperature_celsius) if r.temperature_celsius is not None else None,
            }
            for r in records
        ]
    )


@celery_app.task(name="workers.run_training_job", bind=True)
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
        per_product_summaries = {}

        with _optional_mlflow_run(run_name=f"job-{job_id}", tags={"user_id": str(job.user_id)}):
            for product in products:
                raw = _load_sales_frame(db, product.id)
                if len(raw) < min_train_size + horizon:
                    continue  # not enough history yet for this SKU -- skip, don't fail the whole job

                featured = build_feature_matrix(raw).dropna()
                feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]

                results = benchmark_models(
                    featured,
                    model_names=list(job.selected_models),
                    feature_columns=feature_columns,
                    horizon=horizon,
                    min_train_size=min_train_size,
                )
                best = pick_best_model(results)
                if best is None:
                    continue

                for result in results:
                    if result.fold_metrics:
                        _try(log_model_result, result.model_name, {}, result.mean_metrics)

                per_product_summaries[str(product.id)] = {
                    "best_model": best.model_name,
                    "metrics": best.mean_metrics,
                }

                last_date = featured["record_date"].max()
                future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
                future_df = pd.DataFrame({"record_date": future_dates})
                for col in feature_columns:
                    if col not in ("record_date",):
                        future_df[col] = featured[col].iloc[-1]

                winner = get_model(best.model_name)
                if best.model_name in ("prophet", "pytorch_lstm"):
                    winner.fit(featured, featured["quantity_sold"])
                    preds = winner.predict(future_df)
                else:
                    winner.fit(featured[feature_columns], featured["quantity_sold"])
                    preds = winner.predict(future_df[feature_columns])

                for forecast_date, predicted in zip(future_dates, preds):
                    db.add(
                        ForecastResult(
                            job_id=job.id,
                            product_id=product.id,
                            forecast_date=forecast_date.date(),
                            predicted_quantity=round(float(predicted), 2),
                            model_used=best.model_name,
                        )
                    )

            best_model_name = _most_common_model(per_product_summaries)
            _try(log_job_summary, job_id, best_model_name, per_product_summaries)

        job.status = TrainingJobStatus.COMPLETED
        job.completed_at = datetime.now(timezone.utc)
        job.metrics_summary = per_product_summaries
        job.best_model_name = best_model_name
        db.commit()

        return {"ok": True, "products_forecasted": len(per_product_summaries)}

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
