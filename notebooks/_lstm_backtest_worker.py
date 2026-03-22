"""Runs inventory_forecasting_benchmark.ipynb's LSTM fit+predict in an isolated
subprocess, invoked from the notebook rather than trained in-kernel.

Why: xgboost and torch each bundle their own OpenMP runtime. The backtest
cell trains XGBoost (via SklearnModel) and then this LSTM in the same
long-lived kernel process for every fold -- reproduced hanging indefinitely
(not just slow) even with a trivial 2-SKU/1-fold/1-horizon scope, confirming
a deadlock rather than a throughput problem. Same failure mode diagnosed and
fixed in backend/app/ml/bench.py (per-model subprocess isolation) and
notebooks/_lstm_isolated_demo.py; this is that fix applied to this notebook's
own (more elaborate, per-SKU-windowed) LSTM implementation.

Contract: reads a pickled dict from argv[1], writes a pickled numpy array of
predictions (aligned to input["te_index"]) to argv[2]. Never imported by the
notebook kernel directly -- only ever run via `subprocess.run`.
"""
import pickle
import sys

import numpy as np

LSTM_LOOKBACK = 90
SEQ_COLS = ["units_sold", "is_promo", "discount_pct", "is_holiday", "is_weekend"]


def _windows(d, H, with_target=True):
    cols = [c for c in SEQ_COLS if c in d.columns]
    Xs, ys, idx = [], [], []
    for _sku, g in d.groupby("sku"):
        g = g.sort_values("date")
        arr = g[cols].astype(float).fillna(0).values
        tgt = g[f"y_{H}"].values if with_target else np.full(len(g), np.nan)
        for i in range(LSTM_LOOKBACK, len(g)):
            if with_target and np.isnan(tgt[i]):
                continue
            Xs.append(arr[i - LSTM_LOOKBACK : i])
            ys.append(tgt[i])
            idx.append(g.index[i])
    if not Xs:
        return None, None, None
    return np.stack(Xs).astype("float32"), np.array(ys, "float32"), np.array(idx)


def run(tr, H, full, te_index, seed, epochs=25):
    import torch
    import torch.nn as nn

    torch.set_num_threads(4)  # see RandomForest/XGBoost's n_jobs bound for why

    X, y, _ = _windows(tr, H)
    if X is None:
        return np.full(len(te_index), np.nan)

    mu, sd = X.mean((0, 1)), X.std((0, 1)) + 1e-6
    ymu, ysd = y.mean(), y.std() + 1e-6
    Xn = (X - mu) / sd
    yn = (y - ymu) / ysd

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Net(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.lstm = nn.LSTM(n_in, 64, num_layers=2, batch_first=True, dropout=0.15)
            self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1]).squeeze(-1)

    net = Net(Xn.shape[2]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.HuberLoss()
    ds = torch.utils.data.TensorDataset(torch.tensor(Xn), torch.tensor(yn))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)

    net.train()
    for _ep in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sch.step()

    X_full, _, idx_full = _windows(full, H, with_target=False)
    if X_full is None:
        return np.full(len(te_index), np.nan)

    Xn_full = (X_full - mu) / sd
    net.eval()
    with torch.no_grad():
        p = net(torch.tensor(Xn_full).to(dev)).cpu().numpy()
    p = p * ysd + ymu

    lut = dict(zip(idx_full, p))
    return np.array([lut.get(i, np.nan) for i in te_index], float).clip(0, None)


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        payload = pickle.load(f)

    predictions = run(
        tr=payload["tr"],
        H=payload["H"],
        full=payload["full"],
        te_index=payload["te_index"],
        seed=payload.get("seed", 42),
        epochs=payload.get("epochs", 25),
    )

    with open(sys.argv[2], "wb") as f:
        pickle.dump(predictions, f)
