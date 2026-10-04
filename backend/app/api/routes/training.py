import asyncio
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import SessionLocal, get_db
from app.models.forecast_result import ForecastResult
from app.models.product import Product
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.models.user import User
from app.schemas.forecast import ForecastResultRead
from app.schemas.training import TrainingJobCreate, TrainingJobProgress, TrainingJobRead

router = APIRouter(prefix="/api/v1/training", tags=["training"])

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {TrainingJobStatus.COMPLETED, TrainingJobStatus.FAILED}
POLL_INTERVAL_SECONDS = 1.5


@router.post("/jobs", response_model=TrainingJobRead, status_code=status.HTTP_201_CREATED)
def create_training_job(
    payload: TrainingJobCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TrainingJob:
    job = TrainingJob(
        user_id=current_user.id,
        status=TrainingJobStatus.PENDING,
        selected_models=payload.selected_models,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # deferred import: keeps this route importable even if celery isn't installed/running
    # in a given dev context (e.g. running just the API for frontend work)
    from app.workers.training_task import run_training_job

    try:
        run_training_job.delay(str(job.id), horizon=payload.horizon, min_train_size=payload.min_train_size)
    except Exception as exc:  # whatever the broker transport raises
        logger.exception("Could not enqueue training job %s", job.id)
        # nothing will ever pick this job up, so don't leave it PENDING
        job.status = TrainingJobStatus.FAILED
        job.error_message = "Training queue is unavailable"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Training queue is unavailable -- try again shortly"
        ) from exc

    return job


@router.get("/jobs", response_model=list[TrainingJobRead])
def list_training_jobs(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[TrainingJob]:
    stmt = (
        select(TrainingJob)
        .where(TrainingJob.user_id == current_user.id)
        .order_by(TrainingJob.started_at.desc().nulls_last())
    )
    return list(db.scalars(stmt))


@router.get("/jobs/{job_id}", response_model=TrainingJobRead)
def get_training_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TrainingJob:
    job = db.scalar(select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.user_id == current_user.id))
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Training job not found")
    return job


@router.get("/forecasts/{product_id}", response_model=list[ForecastResultRead])
def get_latest_forecast(
    product_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ForecastResult]:
    """Forecast rows from the most recent completed training job for this product."""
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == current_user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")

    latest_job_id = db.scalar(
        select(ForecastResult.job_id)
        .join(TrainingJob, TrainingJob.id == ForecastResult.job_id)
        .where(ForecastResult.product_id == product.id, TrainingJob.status == TrainingJobStatus.COMPLETED)
        .order_by(TrainingJob.completed_at.desc())
        .limit(1)
    )
    if latest_job_id is None:
        return []

    stmt = (
        select(ForecastResult)
        .where(ForecastResult.product_id == product.id, ForecastResult.job_id == latest_job_id)
        .order_by(ForecastResult.forecast_date)
    )
    return list(db.scalars(stmt))


@router.websocket("/jobs/{job_id}/ws")
async def training_job_progress(websocket: WebSocket, job_id: uuid.UUID) -> None:
    """Streams job status until it reaches a terminal state (COMPLETED/FAILED).

    Polls the DB rather than subscribing to a broker channel -- simple, and
    fast enough at a ~1.5s interval given jobs run for tens of seconds to
    minutes, not milliseconds. A pubsub-based push (e.g. Celery task events
    over Redis) would trade this latency for more moving parts; not worth it
    at this scale.
    """
    await websocket.accept()
    db = SessionLocal()
    try:
        while True:
            job = db.get(TrainingJob, job_id)
            if job is None:
                await websocket.send_json({"error": "job not found"})
                await websocket.close()
                return

            db.refresh(job)
            await websocket.send_json(
                TrainingJobProgress(
                    job_id=job.id,
                    status=job.status,
                    best_model_name=job.best_model_name,
                    error_message=job.error_message,
                ).model_dump(mode="json")
            )

            if job.status in TERMINAL_STATUSES:
                await websocket.close()
                return

            await asyncio.sleep(POLL_INTERVAL_SECONDS)
    except WebSocketDisconnect:
        pass
    finally:
        db.close()
