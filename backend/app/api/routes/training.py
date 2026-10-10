import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.queries import get_owned_product, latest_forecast
from app.core.deps import get_current_user
from app.core.security import decode_access_token
from app.db.session import SessionLocal, get_db
from app.models.forecast_result import ForecastResult
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.models.user import User
from app.schemas.forecast import ForecastResultRead
from app.schemas.training import TrainingJobCreate, TrainingJobProgress, TrainingJobRead

router = APIRouter(prefix="/api/v1/training", tags=["training"])

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {TrainingJobStatus.COMPLETED, TrainingJobStatus.FAILED}
POLL_INTERVAL_SECONDS = 1.5
AUTH_TIMEOUT_SECONDS = 10
ACTIVE_JOB_MAX_AGE = timedelta(hours=2)


@router.post("/jobs", response_model=TrainingJobRead, status_code=status.HTTP_201_CREATED)
def create_training_job(
    payload: TrainingJobCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TrainingJob:
    # Jobs run one at a time and retrain the whole workspace, so a second one
    # would only queue up duplicate work. The age limit is so a job orphaned by
    # a worker crash doesn't block training forever.
    active = db.scalar(
        select(TrainingJob.id)
        .where(
            TrainingJob.user_id == current_user.id,
            TrainingJob.status.in_([TrainingJobStatus.PENDING, TrainingJobStatus.RUNNING]),
            TrainingJob.created_at > datetime.now(timezone.utc) - ACTIVE_JOB_MAX_AGE,
        )
        .limit(1)
    )
    if active is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A training job is already in progress")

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
        .order_by(TrainingJob.created_at.desc())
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
    product = get_owned_product(db, product_id, current_user)

    return latest_forecast(db, product.id)


def _job_progress(job_id: uuid.UUID, user_id: uuid.UUID) -> TrainingJobProgress | None:
    # a session per poll: held open, every watcher would pin a pooled connection
    with SessionLocal() as db:
        job = db.scalar(select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.user_id == user_id))
        if job is None:
            return None
        return TrainingJobProgress(
            job_id=job.id,
            status=job.status,
            best_model_name=job.best_model_name,
            error_message=job.error_message,
        )


@router.websocket("/jobs/{job_id}/ws")
async def training_job_progress(websocket: WebSocket, job_id: uuid.UUID) -> None:
    """Streams job status until it reaches a terminal state (COMPLETED/FAILED).

    The client's first message must be {"token": "<access token>"}. Browsers
    can't set headers on a WebSocket, and a token in the URL would end up in
    access logs.

    Polls the DB rather than subscribing to a broker channel -- simple, and
    fast enough at a ~1.5s interval given jobs run for tens of seconds to
    minutes, not milliseconds.
    """
    await websocket.accept()
    try:
        try:
            message = await asyncio.wait_for(websocket.receive_json(), AUTH_TIMEOUT_SECONDS)
            user_id = decode_access_token(message["token"])
        except (asyncio.TimeoutError, ValueError, KeyError, TypeError):
            user_id = None
        if user_id is None:
            await websocket.close(status.WS_1008_POLICY_VIOLATION, "Authentication required")
            return

        while True:
            progress = await run_in_threadpool(_job_progress, job_id, user_id)
            if progress is None:
                await websocket.send_json({"error": "job not found"})
                break
            await websocket.send_json(progress.model_dump(mode="json"))
            if progress.status in TERMINAL_STATUSES:
                break
            await asyncio.sleep(POLL_INTERVAL_SECONDS)
        await websocket.close()
    except WebSocketDisconnect:
        pass
