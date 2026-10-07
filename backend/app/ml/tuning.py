"""Optuna hyperparameter search for the winning model of a training job.

Runs *after* app.ml.bench has picked a winner, and only searches that model's
own hyperparameter space. Scored on the few most recent CV folds rather than
all of them: every trial refits the model once per fold. The model's defaults
are always the first trial, so a search can only match or beat them on those
folds.

Only models with a hyperparameter space worth searching here are tunable
(TUNABLE_MODELS) -- linear_regression, prophet, and the two naive baselines
have nothing meaningful for this module to search over, so they return {}
immediately without starting a study at all.
"""
from __future__ import annotations

import numpy as np
import optuna

from app.ml.bench import predict_fold_total
from app.ml.cross_validation import Fold, rolling_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNING_FOLDS = 3

# each model's own constructor defaults, so a search starts from them
DEFAULTS = {
    "random_forest": {"n_estimators": 300, "max_depth": 8},
    "xgboost": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05},
    "pytorch_lstm": {"hidden_size": 32, "epochs": 30},
}
TUNABLE_MODELS = set(DEFAULTS)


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


def recent_folds(df, horizon: int, min_train_size: int) -> list[Fold]:
    """The TUNING_FOLDS folds closest to the real forecast origin (fewer if
    there isn't enough history). More than one because each fold is scored on a
    single total, which some hyperparameters will hit by luck."""
    return rolling_splits(df, horizon=horizon, min_train_size=min_train_size)[-TUNING_FOLDS:]


def tune_hyperparameters(
    model_name: str,
    folds: list[Fold],
    feature_columns: list[str],
    target_column: str,
    n_trials: int = 10,
) -> dict:
    """The best hyperparameters found, or {} to keep the model's defaults
    (nothing to tune, nothing to score on, or nothing beat them)."""
    if model_name not in TUNABLE_MODELS or not folds:
        return {}

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name)
        errors = [
            predict_fold_total(model_name, fold, feature_columns, target_column, params)
            - float(fold.test["quantity_sold"].sum())
            for fold in folds
        ]
        return float(np.sqrt(np.mean(np.square(errors))))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(DEFAULTS[model_name])
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False, catch=(Exception,))
    finished = [t for t in study.trials if t.value is not None]
    if not finished:
        return {}
    best = min(finished, key=lambda t: t.value)  # ties go to the earliest, i.e. the defaults
    return {} if best.params == DEFAULTS[model_name] else best.params
