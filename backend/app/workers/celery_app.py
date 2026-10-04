"""Celery application wiring, decoupling long-running ML jobs from the HTTP event loop."""
import sys
from pathlib import Path

from celery import Celery

from app.core.config import settings

# The `celery` command only has the working directory on sys.path while it
# loads this module. Training subprocesses inherit sys.path as it is when they
# spawn, so without this they can't import `app` at all.
_BACKEND_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.append(_BACKEND_ROOT)  # unconditional: it may be there now, but only temporarily

celery_app = Celery(
    "inventory_ai",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.workers.tasks", "app.workers.training_task"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # Not the default prefork pool: its workers are daemonic processes, which
    # aren't allowed children, and app.ml.bench / app.ml.production train in
    # subprocesses. The heavy work happens in those, so threads cost nothing
    # here. One job at a time -- each already fans out across several cores.
    worker_pool="threads",
    worker_concurrency=1,
    worker_prefetch_multiplier=1,
    # fail fast when the broker is down: an HTTP request is waiting on this
    task_publish_retry_policy={"max_retries": 1, "interval_start": 0, "interval_step": 0.2},
    redis_socket_connect_timeout=5,
    # long training runs shouldn't get silently killed by a default visibility
    # timeout shorter than the job itself
    broker_transport_options={"visibility_timeout": 3600, "socket_connect_timeout": 5, "max_retries": 1},
    broker_connection_retry_on_startup=True,
    result_expires=86400,
)
