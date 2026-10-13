# Notebooks

> These are records of earlier experiments, kept with their original outputs.
> `demand_forecasting_demo` predates the direct horizon target (it imports
> `build_future_feature_frame`, since removed) and won't re-run against the current
> code. For current results, train through the app and read the leaderboard.

## `inventory_forecasting_benchmark.ipynb`

The heavier, more complete benchmark: 20 SKUs, all 3 PRD horizons (7/30/90
days), rolling-origin backtest with 3 folds per horizon, all 7 models
(SeasonalNaive and MovingAverage baselines plus Linear/RF/XGBoost/LSTM/
Prophet), WAPE/MASE/MAE/RMSE/sMAPE/Bias/R² per model, SHAP, the Module 2
inventory engine run across the whole catalogue, a What-If latency check
against NFR-PERF-01, and exported artifacts (`artifacts/forecast_model.joblib`,
leaderboard/metrics CSVs) a Celery worker could load directly. Checked in
with real executed outputs — the full backtest took ~16.5 minutes
(63 model/horizon/fold runs) the last time it was run end to end.

Edit cell 2 ("0. Configuration") to point `DATA_PATH` at a real CSV, or leave
`USE_SYNTHETIC_IF_MISSING = True` to run against generated data with zero
downloads, same as it ships.

The LSTM section (`_lstm_backtest_worker.py`) runs in an isolated
subprocess for the same reason described below for `demand_forecasting_demo`
— training XGBoost and then this notebook's LSTM in the same kernel process
reliably deadlocked, reproduced even at trivial scope (2 SKUs, 1 fold),
which is what confirmed it as a genuine deadlock rather than "just slow."

Artifacts land in `artifacts/`/`figures/` next to the notebook (gitignored —
regenerate by re-running rather than expecting them checked in).

## `demand_forecasting_demo.ipynb`

Standalone proof that the forecasting pipeline works — no FastAPI, Postgres,
or Docker needed. Generates realistic synthetic sales history, runs it
through the real `app.features`/`app.ml` pipeline, benchmarks all 5 PRD
models with rolling-origin CV, forecasts forward, and explains the winning
prediction with SHAP. The checked-in copy already has real, executed
outputs (plots, tables, printed metrics) — open it and read.

To re-run it, check out the commit it was written at first:

```bash
cd backend && pip install -r requirements-dev.txt && cd ..
cd notebooks
jupyter notebook demand_forecasting_demo.ipynb
```

Prophet needs a one-time compiled `cmdstan` toolchain (see
[`backend/README.md`](../backend/README.md#local-dev-without-docker)) or
that cell will fail.

## `_lstm_isolated_demo.py` / `_lstm_backtest_worker.py`

Not notebooks — plain scripts their respective notebook shells out to via
`subprocess` for the PyTorch LSTM section specifically (one per notebook,
since `inventory_forecasting_benchmark`'s LSTM does its own per-SKU
windowing and isn't the same model class as the simpler demo's). xgboost and
torch each bundle their own OpenMP runtime; training both in the same
long-lived process (a notebook kernel, or any plain script) reliably
deadlocks on macOS, reproduced during development. `app.ml.bench` solves
this in production with per-model subprocess isolation; these scripts are
the same fix in a form that works from inside a notebook cell, which can't
spawn a `ProcessPoolExecutor` worker the way a normal script can (no
re-importable `__main__`).

## `build_notebook.py`

Regenerates `demand_forecasting_demo.ipynb` from source (cell content lives
in this script, not hand-edited JSON). After changing it, re-run and
re-execute:

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace demand_forecasting_demo.ipynb
```
