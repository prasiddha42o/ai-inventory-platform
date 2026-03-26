# Architecture

## System overview

```
Next.js (App Router) ──REST/WS──▶ FastAPI Gateway ──┬─▶ PostgreSQL (CRUD, auth, workspace isolation)
                                                      └─▶ Redis ──▶ Celery Worker
                                                                       │
                                                    ┌──────────────────┼──────────────────┐
                                                    ▼                  ▼                  ▼
                                             Feature Engine     Model Training Hub    MLflow Registry
                                             (app/features)     (app/ml)              (app/ml/tracking.py)
                                                    └──────────────────┼──────────────────┘
                                                                       ▼
                                                    Inventory Engine + XAI (SHAP) + Scenario Sim
                                                    (app/inventory, app/xai, app/simulation)
```

## Request flow: training a demand forecast

1. `POST /api/v1/training/jobs` creates a `training_jobs` row (`PENDING`) and enqueues
   `workers.run_training_job` on Celery — the HTTP request returns immediately.
2. The worker loads each product's sales history (`app/ml/data_loading.py`), builds the
   feature matrix (`app/features/pipeline.py`), and benchmarks the requested models via
   rolling-origin CV (`app/ml/bench.py`).
3. **Each (model, fold) pair trains in its own subprocess** (`ProcessPoolExecutor` with
   `max_tasks_per_child=1`). This isn't just for parallelism — xgboost and PyTorch each
   bundle their own OpenMP runtime, and loading both into one process reliably deadlocks
   on macOS. A fresh process per fold sidesteps it and keeps one bad model from taking
   the whole job down.
4. The lowest-RMSE model is refit on the full history, forecasts are persisted to
   `forecast_results`, and the job row flips to `COMPLETED` with a metrics summary. MLflow
   logging happens alongside this but is best-effort — a tracking server outage degrades
   to "no experiment history" rather than failing the job.
5. The frontend either polls `GET /api/v1/training/jobs/{id}` or opens
   `WS /api/v1/training/jobs/{id}/ws` for push-style status updates.

## Request flow: a forecast explanation

`GET /api/v1/explanations/{product_id}` retrains the winning model on demand (models
aren't persisted to disk yet — see Roadmap) and runs `shap.TreeExplainer` /
`shap.LinearExplainer` against the most recent feature row, returning a baseline +
signed per-feature contribution list that sums exactly to the prediction. Prophet and
the LSTM are intentionally excluded: Prophet already exposes its own additive
trend/seasonality/regressor decomposition, and forcing either through SHAP's
model-agnostic `KernelExplainer` would be slow and less faithful than what the model
already reports natively.

## Request flow: scenario simulation

`POST /api/v1/simulation/{product_id}` does **not** retrain a model — NFR-PERF-01 asks
for sub-800ms responses, and XGBoost/LSTM training alone can take seconds. Instead it
applies transparent price-elasticity / promo-uplift multipliers on top of the product's
recent demand baseline, then re-runs the same deterministic safety-stock/ROP/ROQ/risk
formulas a real forecast would feed into (see `app/simulation/whatif.py`). It trades
ML-grade accuracy for instant, explainable feedback while a manager explores sliders.

## Multi-tenancy

Every table that isn't shared reference data carries a `user_id` (directly, or via a
`product_id` FK back to a user-owned product). Every route filters by
`current_user.id` at the query level (see `app/api/routes/products.py`'s
`_get_owned_product` pattern) — there is no separate row-level-security layer, so this
convention has to be followed consistently by every new route.

## Known limitations / deliberate simplifications

- **A training job's winning model is persisted** as one artifact (fitted estimator +
  imputer/scaler + feature list — `app.ml.artifacts`), pickled to local disk. The
  explanation endpoint and the ad-hoc prediction endpoint still retrain on demand
  rather than loading it, though, since both need a *different* target (same-day
  quantity_sold) than the artifact was trained against (the direct multi-horizon
  target — see `docs/ROADMAP.md`'s Known deviations section). Swapping local-disk
  pickle for a real artifact store (MLflow's own registry, or S3 + joblib) is the
  natural next step if this needs to scale past a single-process deployment.
- **LSTM isn't SHAP-explainable** in this implementation. Prophet is, via its own
  native trend/seasonality/regressor decomposition rather than SHAP — see above.
- **The WebSocket progress channel polls the DB** rather than subscribing to a broker
  pubsub channel. Simple, and fast enough at these job durations; would need to change
  for sub-second progress granularity.
