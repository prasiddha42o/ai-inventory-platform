# Roadmap

## Shipped

- [x] Auth (JWT + bcrypt), multi-tenant workspace isolation
- [x] Product/sales CRUD
- [x] CSV ingestion: fuzzy schema auto-mapping, null imputation, dedup, IQR/Z outlier
      flagging (reported, not dropped), row validation
- [x] Feature engineering: time, lag (1/7/30/90), rolling (7/30d), business-driver
      covariates, with an on/off toggle per group (FR-FEAT-01)
- [x] Five forecasting models: Linear Regression, Random Forest, XGBoost, Prophet,
      PyTorch LSTM, plus seasonal_naive/moving_average baselines that always run
      alongside whatever candidates a job selects
- [x] Direct multi-horizon forecasting target (predict cumulative demand over the next
      `horizon` days from one forecast origin) — replaces an earlier same-day CV target
      that measured a materially easier problem than the one actually deployed
- [x] Rolling-origin CV with an explicit train/test gap (prevents target-window leakage
      once CV scores a direct horizon-cumulative target instead of a same-day one),
      cut on `record_date` rather than row position
- [x] MAE/RMSE/MAPE/SMAPE/MASE, subprocess-isolated benchmark runner
- [x] Forecast confidence intervals (Prophet's native uncertainty bounds; empirical
      residual-quantile intervals for every other model)
- [x] Async training pipeline (Celery) + MLflow experiment tracking
- [x] Training job API with WebSocket progress (FR-ML-01), full per-model leaderboard
      (not just the winner) surfaced to the frontend
- [x] Optuna hyperparameter search over the winning model's own space, scoped to one
      CV fold; chosen hyperparameters persisted for visibility
- [x] Model artifact persistence, used to explain the forecast that was actually made
- [x] Safety stock / ROP / ROQ engine + 4-tier stockout risk classification, with the
      ROQ and safety-stock-sigma corrections described below
- [x] SHAP-based forecast explanations (tree + linear models) plus Prophet's own native
      trend/seasonality/regressor decomposition, reshaped into the same explanation
      response shape
- [x] What-if scenario simulator, well under the 800ms NFR-PERF-01 target
- [x] CSV/Excel/PDF export (FR-REP-01)
- [x] Dockerized full stack (non-root, optional local Postgres); CI with integration tests
      on real Postgres and a full-stack smoke test
- [x] Product edit/delete, exports, search and training state in the UI; mobile layout
- [x] Login throttling, authenticated job WebSocket, input validation matching the schema

## Not yet built

- [ ] **Temporal Fusion Transformer** — listed as a stretch goal in the original spec;
      the models above already give a meaningful accuracy/interpretability spread,
      and TFT's data and tuning requirements are substantial enough to warrant its own
      pass rather than bolting it on.
- [ ] **LSTM forecast explanations** — still returns the same 400 it always has. Its
      forecast isn't attributable to individual feature values or named components the
      way a tabular model's SHAP values or Prophet's own decomposition are; no clear
      native equivalent exists to surface instead.
- [ ] **Row-level security at the DB layer** — currently enforced by consistent
      `user_id` filtering in every route (see Architecture doc); a Postgres RLS policy
      would make that a database-level guarantee instead of a code convention.
- [ ] **Browser tests in CI** — the UI is type-checked, linted and built there, not driven.

## Known deviations from the PRD

- **Recommended Order Quantity (ROQ)** no longer reads `Target Stock` as the product's
  static `max_stock` field (a flat cap, defaulting to 500 for every SKU regardless of
  how much it actually sells). Target stock is now demand-derived —
  `avg_daily_demand * (lead_time_days + review_period_days) + safety_stock` — so ROQ
  scales with what a product actually sells instead of an arbitrary shared ceiling.
  `max_stock` is unchanged everywhere else (still the OVERSTOCKED threshold in
  `app.inventory.risk`, which was already a reasonable use of it).
- **Safety-stock sigma_d** no longer comes from the spread across a single model's own
  predicted values (`statistics.pstdev(forecast)`), which understates risk for any
  model whose forecast happens to be smooth or flat regardless of how wrong it actually
  is. It's now the model's own per-fold forecast error, persisted from training
  (`residual_std`), falling back to historical demand's std only when no residual data
  exists yet — and which source was used is recorded on the recommendation row rather
  than left silent.
- **Ad-hoc prediction endpoint doesn't reuse a training job's persisted artifact.** A
  job's artifact is trained against the direct multi-horizon target (cumulative demand
  over `horizon` days); the ad-hoc endpoint predicts one specific date's same-day
  demand. Those are different quantities — reusing the horizon-target artifact there
  would silently return a several-day sum labeled as a single day's demand, so the
  endpoint fits its own same-day-target artifact per request instead.
- **Outliers are inserted and reported, not held back for review.** There is no review
  screen, and they are usually the promotions a forecast most needs to learn from;
  dropping one would read as a day with no sales.
