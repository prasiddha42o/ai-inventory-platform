"""Lookups shared by the routes, so "which product is mine" and "which forecast
is current" mean the same thing everywhere."""
import uuid

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.forecast_result import ForecastResult
from app.models.product import Product
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.models.user import User


def get_owned_product(db: Session, product_id: uuid.UUID, user: User) -> Product:
    """404s for another user's product: this is the workspace isolation boundary."""
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")
    return product


def latest_job(db: Session, product_id: uuid.UUID) -> TrainingJob | None:
    """The most recent completed job that forecast this product."""
    return db.scalar(
        select(TrainingJob)
        .join(ForecastResult, ForecastResult.job_id == TrainingJob.id)
        .where(ForecastResult.product_id == product_id, TrainingJob.status == TrainingJobStatus.COMPLETED)
        .order_by(TrainingJob.completed_at.desc())
        .limit(1)
    )


def forecast_rows(db: Session, product_id: uuid.UUID, job_id: uuid.UUID) -> list[ForecastResult]:
    return list(
        db.scalars(
            select(ForecastResult)
            .where(ForecastResult.product_id == product_id, ForecastResult.job_id == job_id)
            .order_by(ForecastResult.forecast_date)
        )
    )


def latest_forecast(db: Session, product_id: uuid.UUID) -> list[ForecastResult]:
    job = latest_job(db, product_id)
    return forecast_rows(db, product_id, job.id) if job else []
