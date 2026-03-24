"""Optuna hyperparameter search for the winning model of a training job.

Runs *after* app.ml.bench has already picked a winner via full rolling CV --
this doesn't re-run model selection, it only searches within one model's own
hyperparameter space, and only for the model that already won. Scoped to a
single "innermost" fold (the most recent one, closest to the actual forecast
origin) rather than every fold bench.py evaluated: an Optuna study fits a
fresh model per trial, and repeating that across every CV fold for every
trial would multiply an already-expensive full benchmark run by `n_trials`.
The tradeoff this accepts: a trial's score is one fold's estimate, not the
full-CV mean bench.py's leaderboard reports, so it's a proxy for "which
hyperparameters generalize" rather than a restatement of it.

Only models with a hyperparameter space worth searching here are tunable
(TUNABLE_MODELS) -- linear_regression, prophet, and the two naive baselines
have nothing meaningful for this module to search over, so they return {}
immediately without starting a study at all.
"""
from __future__ import annotations

import numpy as np
import optuna

from app.ml.cross_validation import Fold, rolling_splits
from app.ml.metrics import rmse
from app.ml.models.registry import get_model

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNABLE_MODELS = {"random_forest", "xgboost", "pytorch_lstm"}
# same set app.ml.bench.DAILY_HISTORY_MODELS uses for prophet/lstm/baselines,
# duplicated (not imported) to avoid this module depending on bench's process-
# pool machinery just for one constant.
DAILY_HISTORY_MODELS = {"prophet", "pytorch_lstm", "seasonal_naive", "moving_average"}


def _suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        }
    if model_name == "pytorch_lstm":
        return {
            "hidden_size": trial.suggest_categorical("hidden_size", [16, 32, 64]),
            "epochs": trial.suggest_int("epochs", 10, 50, step=10),
        }
    return {}


def innermost_fold(df, horizon: int, min_train_size: int) -> Fold | None:
    """The most recent CV fold rolling_splits would produce -- the one
    closest to the actual forecast origin -- or None if there aren't enough
    rows for even one. Tuning against this instead of the full fold set is
    what keeps an Optuna study's cost bounded (see module docstring).
    """
    folds = rolling_splits(df, horizon=horizon, min_train_size=min_train_size)
    return folds[-1] if folds else None


def tune_hyperparameters(
    model_name: str,
    fold: Fold,
    feature_columns: list[str],
    target_column: str,
    n_trials: int = 10,
) -> dict:
    """Returns the best hyperparameter dict found for `model_name` on `fold`,
    or {} for a model outside TUNABLE_MODELS (no study is started at all --
    nothing to tune, not a degenerate zero-trial search).
    """
    if model_name not in TUNABLE_MODELS:
        return {}

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name)
        model = get_model(model_name, **params)

        if model_name in DAILY_HISTORY_MODELS:
            model.fit(fold.train, fold.train["quantity_sold"])
            preds = model.predict(fold.test)
            pred_total = float(np.sum(preds))
            true_total = float(fold.test["quantity_sold"].sum())
            return abs(pred_total - true_total)

        model.fit(fold.train[feature_columns], fold.train[target_column])
        preds = np.asarray(model.predict(fold.test[feature_columns]), dtype=float)
        true_values = fold.test[target_column].to_numpy(dtype=float)
        return rmse(true_values, preds)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params
