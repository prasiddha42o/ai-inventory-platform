# Backend — FastAPI service

## Local dev (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

## Tests

```bash
pytest --cov=app --cov-report=term-missing
```

## Structure

```
app/
  api/routes/     FastAPI routers (auth, products, sales, ingestion, training, inventory, xai, simulation, export)
  core/           config, security helpers
  db/             SQLAlchemy engine/session, models
  models/         ORM models
  schemas/        Pydantic request/response schemas
  features/       feature engineering (time, lag, rolling, business drivers)
  ml/models/      forecasting model implementations + registry
  inventory/      safety stock / ROP / ROQ / risk tiering
  xai/            SHAP explanation pipeline
  simulation/     what-if scenario engine
  workers/        Celery app + tasks
  export/         PDF/CSV/Excel report generation
  tests/          pytest suite
```
