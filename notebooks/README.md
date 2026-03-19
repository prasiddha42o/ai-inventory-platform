# Notebooks

## `demand_forecasting_demo.ipynb`

Standalone proof that the forecasting pipeline works — no FastAPI, Postgres,
or Docker needed. Generates realistic synthetic sales history, runs it
through the real `app.features`/`app.ml` pipeline, benchmarks all 5 PRD
models with rolling-origin CV, forecasts forward, and explains the winning
prediction with SHAP. The checked-in copy already has real, executed
outputs (plots, tables, printed metrics) — open it and read, no need to
re-run anything.

To re-run it yourself:

```bash
cd backend && pip install -r requirements-dev.txt && cd ..
cd notebooks
jupyter notebook demand_forecasting_demo.ipynb
```

Prophet needs a one-time compiled `cmdstan` toolchain (see
[`backend/README.md`](../backend/README.md#local-dev-without-docker)) or
that cell will fail.

## `_lstm_isolated_demo.py`

Not a notebook — a plain script the notebook shells out to via `subprocess`
for the PyTorch LSTM section specifically. xgboost and torch each bundle
their own OpenMP runtime; training both in the same long-lived process (a
notebook kernel, or any plain script) reliably deadlocks on macOS,
reproduced during development. `app.ml.bench` solves this in production
with per-model subprocess isolation; this script is the same fix in a form
that works from inside a notebook cell, which can't spawn a
`ProcessPoolExecutor` worker the way a normal script can (no re-importable
`__main__`).

## `build_notebook.py`

Regenerates `demand_forecasting_demo.ipynb` from source (cell content lives
in this script, not hand-edited JSON). After changing it, re-run and
re-execute:

```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace demand_forecasting_demo.ipynb
```
