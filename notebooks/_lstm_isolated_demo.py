"""Trains/evaluates the PyTorch LSTM in its own process.

Run as a subprocess from the notebook rather than imported directly, for the
same reason app/ml/bench.py isolates each model into its own worker process:
xgboost and torch each bundle their own OpenMP runtime, and loading both into
one long-lived process (exactly what a notebook kernel is) reliably deadlocks
on macOS. This script only ever imports torch, never xgboost, so it's safe
to run standalone -- it just can't be imported into the same kernel that
already trained xgboost/random_forest earlier in the notebook.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from datetime import date, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.features.future_frame import build_future_feature_frame  # noqa: E402
from app.features.pipeline import build_feature_matrix  # noqa: E402
from app.ml.cross_validation import rolling_splits  # noqa: E402
from app.ml.metrics import compute_all_metrics  # noqa: E402
from app.ml.models.lstm_model import LSTMModel  # noqa: E402
from app.scripts.seed_demo_data import PRODUCTS, generate_sales_rows  # noqa: E402

SKU = sys.argv[1] if len(sys.argv) > 1 else "SKU-MILK-1L"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 200

spec = next(p for p in PRODUCTS if p.sku == SKU)
start = date.today() - timedelta(days=DAYS)
raw = pd.DataFrame(generate_sales_rows(spec, start, DAYS))
featured = build_feature_matrix(raw).dropna().reset_index(drop=True)

folds = rolling_splits(featured, horizon=7, min_train_size=60)
fold_metrics = []
for fold in folds:
    model = LSTMModel(sequence_length=14, epochs=20)
    model.fit(fold.train, fold.train["quantity_sold"])
    preds = model.predict(fold.test)
    fold_metrics.append(
        compute_all_metrics(fold.test["quantity_sold"].to_numpy(dtype=float), np.asarray(preds, dtype=float))
    )

mean_metrics = {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0]}
print(f"METRICS {mean_metrics}")

final_model = LSTMModel(sequence_length=14, epochs=20)
final_model.fit(featured, featured["quantity_sold"])
future_df = build_future_feature_frame(featured, [], horizon=14)
preds = final_model.predict(future_df)
for d, p in zip(future_df["record_date"], preds):
    print(f"FORECAST {d.date()} {p:.1f}")
