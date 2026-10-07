"""PyTorch LSTM: captures long-range temporal dependencies for high-volume SKUs.

Unlike the tabular models, this one needs sequences rather than flat feature
rows, so `fit`/`predict` reshape the incoming (already-lagged) feature matrix
into (samples, timesteps, 1) windows internally -- callers still just pass a
plain DataFrame/Series like every other ForecastModel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml.models.base import ForecastModel

DEFAULT_SEQUENCE_LENGTH = 14


class _LSTMNet:
    """Lazily-built to avoid importing torch until an LSTM model is actually used."""

    def __init__(self, hidden_size: int = 32, num_layers: int = 1):
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
                self.head = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :]).squeeze(-1)

        self.module = _Net()


class LSTMModel(ForecastModel):
    """Deep sequence model over the target's own recent history."""

    name = "pytorch_lstm"
    architecture_type = "deep_sequence_model"

    def __init__(
        self,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        hidden_size: int = 32,
        num_layers: int = 1,
        epochs: int = 30,
        learning_rate: float = 1e-3,
        target_column: str = "quantity_sold",
        **hyperparameters,
    ):
        super().__init__(**hyperparameters)
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.target_column = target_column
        self._net = None
        self._mean = 0.0
        self._std = 1.0
        self._last_window: np.ndarray | None = None

    # _Net is defined inside a function (so torch stays a deferred import) and
    # so can't be pickled by reference; store its weights and rebuild it.
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if self._net is not None:
            state["_net"] = {name: tensor.numpy() for name, tensor in self._net.state_dict().items()}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self._net is not None:
            import torch

            weights = {name: torch.from_numpy(array.copy()) for name, array in self._net.items()}
            self._net = _LSTMNet(self.hidden_size, self.num_layers).module
            self._net.load_state_dict(weights)

    def _windows(self, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i in range(self.sequence_length, len(series)):
            xs.append(series[i - self.sequence_length : i])
            ys.append(series[i])
        return np.array(xs), np.array(ys)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LSTMModel":
        import torch
        import torch.nn as nn

        # bounded for the same reason RandomForest/XGBoost bound n_jobs: several
        # models train back-to-back in one worker process, and torch's default
        # of "use every core" fights their thread pools for the same cores.
        torch.set_num_threads(4)

        series = y.to_numpy(dtype="float32")
        self._mean, self._std = float(series.mean()), float(series.std() or 1.0)
        normalized = (series - self._mean) / self._std

        x_windows, y_windows = self._windows(normalized)
        if len(x_windows) == 0:
            raise ValueError(
                f"Need at least {self.sequence_length + 1} observations to train the LSTM, got {len(series)}"
            )

        torch.manual_seed(42)  # same data, same forecast -- as every other model here
        self._net = _LSTMNet(self.hidden_size, self.num_layers).module
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()

        x_tensor = torch.tensor(x_windows).unsqueeze(-1)
        y_tensor = torch.tensor(y_windows)

        self._net.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self._net(x_tensor)
            loss = loss_fn(preds, y_tensor)
            loss.backward()
            optimizer.step()

        self._last_window = normalized[-self.sequence_length :].copy()
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Autoregressively forecasts len(X) steps forward from the training tail.

        The LSTM only knows about its own target history, so X's row count
        sets the forecast horizon rather than supplying new feature rows.
        """
        import torch

        if self._net is None:
            raise RuntimeError("Model must be fit before predict")

        self._net.eval()
        horizon = len(X)
        if self._last_window is None:
            raise RuntimeError("No training history retained; call fit() first")

        preds = []
        window = self._last_window.copy()
        with torch.no_grad():
            for _ in range(horizon):
                x_tensor = torch.tensor(window, dtype=torch.float32).view(1, self.sequence_length, 1)
                next_val = self._net(x_tensor).item()
                preds.append(next_val)
                window = np.roll(window, -1)
                window[-1] = next_val

        preds = np.array(preds) * self._std + self._mean
        return np.clip(preds, a_min=0, a_max=None)
