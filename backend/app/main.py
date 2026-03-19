"""FastAPI application entrypoint."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


@app.get("/health", tags=["system"])
def health_check() -> dict:
    """Liveness probe used by Docker/CI and uptime checks."""
    return {"status": "ok", "environment": settings.environment}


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
