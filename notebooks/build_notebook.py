"""Generates demand_forecasting_demo.ipynb as a proper .ipynb (nbformat 4).

Not itself part of the deliverable -- run once to (re)build the notebook,
then `jupyter nbconvert --execute` it so the checked-in .ipynb has real,
executed outputs rather than just source.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""\
# Demand Forecasting — end-to-end proof it works

Standalone notebook, no FastAPI/Postgres/Docker required — just the `app.*`
modules from `backend/`, run directly. This trains all 5 models from the PRD
(Linear Regression, Random Forest, XGBoost, Prophet, PyTorch LSTM) against
synthetic-but-realistic sales history, benchmarks them with rolling-origin
CV, forecasts forward, and explains the winning forecast with SHAP.

Every cell below is actually executed — the outputs are real, not written by
hand.
""")

code("""\
import sys, os, warnings
sys.path.insert(0, os.path.abspath("../backend"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.grid"] = True
""")

md("""\
## 1. Generate sales history

Reuses `app.scripts.seed_demo_data` — the same generator the app uses to
seed a fresh database — so this notebook and the running app are demoing
identical data, not two different fake datasets. "Whole Milk 1L" has weekly
seasonality (weekend bump), a mild upward trend, ~8% of days on promotion,
and a few fixed holidays.
""")

code("""\
from app.scripts.seed_demo_data import PRODUCTS, generate_sales_rows
from datetime import date, timedelta

spec = next(p for p in PRODUCTS if p.sku == "SKU-MILK-1L")
start = date.today() - timedelta(days=200)
raw = pd.DataFrame(generate_sales_rows(spec, start, 200))

print(raw.shape)
raw.tail()
""")

code("""\
fig, ax = plt.subplots()
ax.plot(raw["record_date"], raw["quantity_sold"], linewidth=1)
promo_days = raw[raw["is_promotion"]]
ax.scatter(promo_days["record_date"], promo_days["quantity_sold"], color="orange", s=15, label="promo day", zorder=3)
ax.set_title(f"{spec.name} — 200 days of daily demand")
ax.set_ylabel("units sold")
ax.legend()
plt.show()
""")

md("""\
## 2. Feature engineering

The real pipeline from `app.features.pipeline` — time features (day of
week/month/quarter/weekend/holiday), lag features (1/7/30/90 day), rolling
stats (7-day mean/std, 30-day min/max), and business drivers (price delta,
promo flag, weather code). `NON_FEATURE_COLUMNS` excludes both identifiers
and raw columns that have an engineered replacement (`weather_condition` in
particular — a raw string column that would otherwise crash sklearn/xgboost
at fit time, a real bug caught while building this).
""")

code("""\
from app.features.pipeline import build_feature_matrix
from app.ml.data_loading import NON_FEATURE_COLUMNS

featured = build_feature_matrix(raw).dropna().reset_index(drop=True)
feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]

print(f"{len(featured)} rows after dropping lag/rolling warm-up NaNs")
print(f"{len(feature_columns)} feature columns:", feature_columns)
""")

md("""\
## 3. Benchmark models with rolling-origin CV

Linear Regression, Random Forest, XGBoost, and Prophet, trained sequentially
in-process here (notebook-safe). PyTorch LSTM is deliberately **not** in this
loop — see the next section for why.

This is the same rolling-origin CV as `app.ml.cross_validation` /
`app.ml.bench`: each fold trains on an expanding window and evaluates on the
next `horizon` days strictly after it, never on data the model could have
seen. Production (`app.ml.bench.benchmark_models`) runs each model in its
own subprocess for parallelism + isolation; a notebook kernel can't spawn
subprocesses that re-import the kernel itself, so this loop is sequential —
the CV logic is identical, just not parallelized.
""")

code("""\
from app.ml.cross_validation import rolling_splits
from app.ml.metrics import compute_all_metrics
from app.ml.models.registry import get_model

MODEL_NAMES = ["linear_regression", "random_forest", "xgboost", "prophet"]
folds = rolling_splits(featured, horizon=7, min_train_size=60)
print(f"{len(folds)} CV folds")

results = {name: [] for name in MODEL_NAMES}
for name in MODEL_NAMES:
    for fold in folds:
        model = get_model(name)
        if name == "prophet":
            model.fit(fold.train, fold.train["quantity_sold"])
            preds = model.predict(fold.test)
        else:
            model.fit(fold.train[feature_columns], fold.train["quantity_sold"])
            preds = model.predict(fold.test[feature_columns])
        results[name].append(
            compute_all_metrics(fold.test["quantity_sold"].to_numpy(dtype=float), np.asarray(preds, dtype=float))
        )

summary = []
for name, fold_metrics in results.items():
    row = {"model": name, "folds": len(fold_metrics)}
    row.update({k: np.mean([f[k] for f in fold_metrics]) for k in fold_metrics[0]})
    summary.append(row)

summary_df = pd.DataFrame(summary).sort_values("rmse").reset_index(drop=True)
summary_df
""")

code("""\
best_name = summary_df.iloc[0]["model"]
print(f"Best model by RMSE: {best_name}")

fig, ax = plt.subplots()
ax.bar(summary_df["model"], summary_df["rmse"], color="#4c6ef5")
ax.set_ylabel("RMSE (lower is better)")
ax.set_title("Rolling-CV RMSE by model")
plt.show()
""")

md("""\
## 4. PyTorch LSTM — run in an isolated subprocess

xgboost and torch each bundle their own OpenMP runtime. Training an xgboost
model and then a PyTorch model in the *same* long-lived process reliably
deadlocks on this machine — reproduced during development, not
hypothetical. `app.ml.bench` fixes this in production by giving every
(model, fold) pair its own subprocess (`ProcessPoolExecutor` with
`max_tasks_per_child=1`, so pooled workers never get reused across model
types). A notebook kernel can't be torn down and rebuilt between cells the
way a process pool worker can — so this cell shells out to a plain Python
subprocess instead, the same isolation trick in a form that survives a long
kernel session.
""")

code("""\
import subprocess, sys, re

result = subprocess.run(
    [sys.executable, "_lstm_isolated_demo.py", "SKU-MILK-1L", "200"],
    capture_output=True, text=True, cwd=".",
)
print(result.stdout)
if result.returncode != 0:
    print(result.stderr[-2000:])
""")

code("""\
lines = result.stdout.strip().splitlines()
metrics_line = next(l for l in lines if l.startswith("METRICS"))
lstm_metrics = eval(metrics_line.replace("METRICS ", ""))
lstm_row = {"model": "pytorch_lstm", "folds": len(folds), **lstm_metrics}

comparison_df = pd.concat([summary_df, pd.DataFrame([lstm_row])], ignore_index=True).sort_values("rmse").reset_index(drop=True)
comparison_df
""")

md("""\
## 5. Forecast the next 14 days with the winning model

Using `app.features.future_frame.build_future_feature_frame` — this
recomputes calendar features (day-of-week, month, weekend, holiday) for each
actual future date rather than naively carrying the last training row's
values forward, which was another real bug caught while building this: the
naive version produces a suspiciously flat multi-day forecast because
day-of-week never changes across the horizon. Non-calendar features (price,
promo, weather) are still carried forward, since the model genuinely can't
know tomorrow's promotion calendar — that's an intentional simplification,
not a bug.
""")

code("""\
from app.features.future_frame import build_future_feature_frame

winner = get_model(best_name)
future_df = build_future_feature_frame(featured, feature_columns, horizon=14)

if best_name == "prophet":
    winner.fit(featured, featured["quantity_sold"])
    preds = winner.predict(future_df)
else:
    winner.fit(featured[feature_columns], featured["quantity_sold"])
    preds = winner.predict(future_df[feature_columns])

forecast_df = pd.DataFrame({"record_date": future_df["record_date"], "predicted_quantity": preds})
forecast_df
""")

code("""\
fig, ax = plt.subplots()
recent = raw.tail(45)
ax.plot(recent["record_date"], recent["quantity_sold"], label="actual (last 45 days)", color="#495057")
ax.plot(forecast_df["record_date"], forecast_df["predicted_quantity"], label=f"forecast ({best_name})", color="#f76707", marker="o", markersize=3)
ax.axvline(raw["record_date"].max(), color="gray", linestyle="--", linewidth=1)
ax.set_title("Actual demand vs. 14-day forecast")
ax.set_ylabel("units")
ax.legend()
plt.show()
""")

md("""\
## 6. Explain the forecast with SHAP

Only tree/linear models are explained this way — Prophet already exposes
its own trend/seasonality/regressor decomposition (a more natural
explanation for that model than forcing it through SHAP's much slower
model-agnostic KernelExplainer), and LSTM predictions aren't attributable to
individual feature values the same way. If Prophet won above, this section
explains the best of the *remaining* explainable models instead so there's
always a concrete SHAP breakdown to show.
""")

code("""\
from app.xai.shap_explainer import explain_prediction, TREE_MODEL_NAMES, LINEAR_MODEL_NAMES

EXPLAINABLE = TREE_MODEL_NAMES | LINEAR_MODEL_NAMES
explain_target = best_name if best_name in EXPLAINABLE else comparison_df[comparison_df["model"].isin(EXPLAINABLE)].iloc[0]["model"]

explain_model = get_model(explain_target)
explain_model.fit(featured[feature_columns], featured["quantity_sold"])

row = featured[feature_columns].iloc[[-1]]
background = featured[feature_columns].sample(min(30, len(featured)), random_state=42)
explanation = explain_prediction(explain_model, row, background)

print(f"Model: {explain_target}")
print(f"Baseline (expected value over background sample): {explanation.baseline:.1f} units")
for c in explanation.contributions:
    sign = "+" if c.contribution >= 0 else ""
    print(f"  {c.feature:20s} {sign}{c.contribution:6.2f}")
print(f"  {'=> final prediction':20s} {explanation.predicted_total:6.1f}")
""")

code("""\
top = sorted(explanation.contributions, key=lambda c: abs(c.contribution), reverse=True)[:8]
fig, ax = plt.subplots()
colors = ["#2f9e44" if c.contribution >= 0 else "#e03131" for c in top]
ax.barh([c.feature for c in reversed(top)], [c.contribution for c in reversed(top)], color=list(reversed(colors)))
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title(f"SHAP feature contributions — {explain_target}")
ax.set_xlabel("contribution to prediction (units)")
plt.show()
""")

md("""\
## Where this lives in the app

Everything above is exactly what runs in production, just orchestrated
differently:

| Here | In the app |
|---|---|
| `generate_sales_rows` | `POST /api/v1/ingestion/*` (CSV upload) or `app.scripts.seed_demo_data` |
| sequential CV loop | `app.ml.bench.benchmark_models` (parallel, subprocess-isolated) — called from `app.workers.training_task` (Celery) |
| `build_future_feature_frame` + `.predict()` | same call, inside the Celery task |
| `explain_prediction` | `GET /api/v1/explanations/{product_id}` |

Run `python -m app.scripts.seed_demo_data --email you@example.com` against a
real database, then use the "Run training job" button on a product page to
see this same pipeline execute through the actual API + Celery worker + UI.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

with open("demand_forecasting_demo.ipynb", "w") as f:
    nbf.write(nb, f)

print("wrote demand_forecasting_demo.ipynb")
