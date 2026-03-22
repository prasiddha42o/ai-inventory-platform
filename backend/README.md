# Backend — FastAPI service

## Local dev (without Docker)

Run all of this from **this directory** (`backend/`), not the repo root —
`requirements-dev.txt`, `.env.example`, and the `app` package all live here.

```bash
cd backend   # skip if you're already here
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

If you'll be training models locally (running the Celery worker, or the
notebook in `notebooks/`), Prophet needs a one-time compiled toolchain that
`pip install` alone doesn't set up:

```bash
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

Without it, `ProphetModel.fit()` fails with `AttributeError: 'Prophet'
object has no attribute 'stan_backend'` -- only at fit time, not at import,
so it's easy to not notice until you actually try to train.

## Tests

```bash
pytest --cov=app --cov-report=term-missing
```

## Demo data

A fresh database has no products or sales history, so the dashboard is empty
and there's nothing to train against. Seed some:

```bash
python -m app.scripts.seed_demo_data --email you@example.com
```

Creates 5 products spanning different demand patterns (grocery with weekly
seasonality + promos, electronics with rare big promo spikes, a
weather-sensitive beverage, mildly trending stationery) with 150 days of
realistic daily sales history each. Re-run with `--reset` to regenerate.
This does *not* create forecasts -- run a training job through the app (or
`POST /api/v1/training/jobs`) against the seeded history for that.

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
