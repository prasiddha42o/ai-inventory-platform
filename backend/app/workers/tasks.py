from app.workers.celery_app import celery_app


@celery_app.task(name="workers.ping")
def ping() -> str:
    """Trivial liveness task for verifying broker/worker wiring end to end."""
    return "pong"
