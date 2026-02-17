"""Celery application wiring, decoupling long-running ML jobs from the HTTP event loop."""
from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "inventory_ai",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # long training runs shouldn't get silently killed by a default visibility
    # timeout shorter than the job itself
    broker_transport_options={"visibility_timeout": 3600},
    result_expires=86400,
)
