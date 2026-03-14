# Roadmap

## Shipped

- [x] Auth (JWT + bcrypt), multi-tenant workspace isolation
- [x] Product/sales CRUD
- [x] CSV ingestion: fuzzy schema auto-mapping, null imputation, dedup, IQR/Z outlier
      flagging, row validation
- [x] Feature engineering: time, lag (1/7/30/90), rolling (7/30d), business-driver
      covariates, with an on/off toggle per group (FR-FEAT-01)
- [x] Five forecasting models: Linear Regression, Random Forest, XGBoost, Prophet,
      PyTorch LSTM
- [x] Rolling-origin CV, MAE/RMSE/MAPE/SMAPE, subprocess-isolated benchmark runner
- [x] Async training pipeline (Celery) + MLflow experiment tracking
- [x] Training job API with WebSocket progress (FR-ML-01)
- [x] Safety stock / ROP / ROQ engine + 4-tier stockout risk classification
- [x] SHAP-based forecast explanations (tree + linear models)
- [x] What-if scenario simulator, well under the 800ms NFR-PERF-01 target
- [x] CSV/Excel/PDF export (FR-REP-01)
- [x] Dockerized full stack, GitHub Actions CI

## Not yet built

- [ ] **Temporal Fusion Transformer** — listed as a stretch goal in the original spec;
      the five models above already give a meaningful accuracy/interpretability spread,
      and TFT's data and tuning requirements are substantial enough to warrant its own
      pass rather than bolting it on.
- [ ] **Model artifact persistence** — trained models are retrained on demand today
      (see `docs/ARCHITECTURE.md`); a registry-backed artifact store would remove that
      redundant work and enable true point-in-time model serving.
- [ ] **SHAP support for Prophet/LSTM** — Prophet's native decomposition should be
      surfaced through the same explanation endpoint shape rather than left as a 400.
- [ ] **Row-level security at the DB layer** — currently enforced by consistent
      `user_id` filtering in every route (see Architecture doc); a Postgres RLS policy
      would make that a database-level guarantee instead of a code convention.
- [ ] **Optuna hyperparameter search** — the dependency is wired in (`requirements.txt`)
      but not yet plugged into the training task; models currently train with fixed
      defaults.
- [ ] npm audit currently reports several `next@14.2.x` advisories with no 14.x fix
      available; a Next 15/16 migration is the real fix and is being tracked separately
      from routine dependency bumps given the App Router surface area involved.
