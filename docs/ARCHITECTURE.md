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
2. The worker loads each product's sales history as a gapless daily calendar
   (`app/ml/data_loading.py`; a day with no record counts as no sales), builds the
   feature matrix (`app/features/pipeline.py`), and benchmarks the requested models plus
   two always-on baselines via rolling-origin CV (`app/ml/bench.py`). Every model
   forecasts the same total over the same days from the same origin.
3. **Each (model, fold) pair trains in its own subprocess**, and so does the winner's
   tuning and final fit (`app/ml/production.py`). xgboost and PyTorch each bundle their
   own OpenMP runtime, and loading both into one process deadlocks on macOS. It also
   keeps one crashing model from taking the job down. Because Celery's default prefork
   workers may not have child processes, the worker uses the thread pool.
4. The lowest-RMSE model (among those that completed every fold) is tuned, refit on the
   full history and saved; its forecast goes to `forecast_results` and the job flips to
   `COMPLETED` with a metrics summary. Products that can't be forecast are skipped, with
   the reason in `error_message`; a job that forecasts nothing is `FAILED`. MLflow
   logging is best-effort.
5. The frontend polls `GET /api/v1/training/jobs`; API clients can instead open
   `WS /api/v1/training/jobs/{id}/ws` for push-style status updates (first message:
   `{"token": "<access token>"}`).

## Request flow: a forecast explanation

`GET /api/v1/explanations/{product_id}` explains the forecast currently shown: the whole
horizon's total, at the day it was made, using the model artifact the worker saved. If
that file isn't available it refits the same model with the same hyperparameters. Tree
and linear models go through SHAP; Prophet reports its own trend/seasonality
decomposition. The LSTM and the baselines work from past demand alone, so there is
nothing to attribute and the endpoint says so.

## Request flow: an ad-hoc prediction

`POST /api/v1/predictions/{product_id}` predicts one day, up to 90 past the last sale,
under chosen conditions. It fits on request: for a day *k* ahead, every demand feature
looks back from *k* days before its row, which is what would really be known. A training
artifact can't serve this, since it predicts a horizon total.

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
`current_user.id` at the query level (`get_owned_product` in `app/api/queries.py`) — there is no separate row-level-security layer, so this
convention has to be followed consistently by every new route. `TestWorkspaceIsolation` in
the integration tests checks each one. SKUs are unique per user.

## Known limitations / deliberate simplifications

- **Model artifacts are pickles on local disk** (`app.ml.artifacts`), shared between the
  API and worker through a volume. Several hosts would need an object store or MLflow's
  registry. Only load artifacts this app wrote: unpickling runs code.
- **Upload previews and failed-login counts live in the API process's memory.** Several
  API processes would need them in Redis. Behind a reverse proxy, login throttling also
  needs the proxy's forwarded client address, or all clients share one.
- **Forecasts from direct models are flat** across the horizon: they predict one total,
  spread evenly for display.
- **Training covers the whole workspace** and one job runs at a time: about two to three minutes
  for five products with every model.
- **One worker is assumed.** On start it fails any job still marked running, since that
  job died with the previous worker; a second worker would need a per-worker lease.
- **Holidays are a short fixed-date US list.**
- **The WebSocket progress channel polls the DB** rather than subscribing to a broker
  pubsub channel. Simple, and fast enough at these job durations; would need to change
  for sub-second progress granularity.
