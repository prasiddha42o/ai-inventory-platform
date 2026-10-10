"""FastAPI application entrypoint."""
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.routes import (
    auth,
    explanations,
    export,
    ingestion,
    inventory,
    predictions,
    products,
    sales,
    simulation,
    training,
)
from app.core.config import settings
from app.db.session import get_db

app = FastAPI(
    title=settings.app_name,
    description="Decision support API for demand forecasting and inventory optimisation.",
    version="0.1.0",
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's default minus the offending input: echoing it back would
    reflect passwords, and crashes outright on a NaN (not valid JSON)."""
    detail = [{"type": e["type"], "loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)


@app.get("/health", tags=["system"])
def health_check() -> dict:
    """Liveness probe used by Docker/CI and uptime checks."""
    return {"status": "ok", "environment": settings.environment}


@app.get("/health/ready", tags=["system"])
def readiness_check(db: Session = Depends(get_db)) -> dict:
    """Readiness probe: can this process actually serve requests?"""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Database unavailable") from exc
    return {"status": "ready"}


app.include_router(auth.router)
app.include_router(products.router)
app.include_router(sales.router)
app.include_router(ingestion.router)
app.include_router(training.router)
app.include_router(inventory.router)
app.include_router(explanations.router)
app.include_router(simulation.router)
app.include_router(export.router)
app.include_router(predictions.router)
