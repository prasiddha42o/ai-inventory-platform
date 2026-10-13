import logging
from datetime import datetime, timezone

from celery.signals import worker_ready
from sqlalchemy import update

from app.db.session import SessionLocal
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(name="workers.ping")
def ping() -> str:
    """Trivial liveness task for verifying broker/worker wiring end to end."""
    return "pong"


@worker_ready.connect
def fail_interrupted_jobs(**_) -> None:
    """A job still RUNNING when the worker starts died with the previous one.
    Left alone, it would block its owner from training until it aged out.

    Assumes a single worker, as deployed here: with several, one restarting
    would fail the others' running jobs.
    """
    try:
        with SessionLocal() as db:
            failed = db.execute(
                update(TrainingJob)
                .where(TrainingJob.status == TrainingJobStatus.RUNNING)
                .values(
                    status=TrainingJobStatus.FAILED,
                    error_message="Interrupted by a worker restart -- run it again",
                    completed_at=datetime.now(timezone.utc),
                )
            ).rowcount
            db.commit()
        if failed:
            logger.warning("Marked %d interrupted training job(s) as failed", failed)
    except Exception:  # the worker should still start if the database is briefly away
        logger.exception("Could not check for interrupted training jobs")
