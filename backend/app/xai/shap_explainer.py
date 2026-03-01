"""Decomposes one forecast into human-readable business-driver contributions.

Matches the PRD's worked example: a baseline (expected value over the
background sample) plus a signed contribution per feature that sums to the
model's actual prediction for that row.

    Baseline Demand (Mean): 500 units
    + Active Promotional Discount (15%): +45 units
    + Holiday Flag (Labor Day Weekend): +20 units
    ...
    Final Model Demand Prediction: 550 units

Only tree-based (Random Forest, XGBoost) and linear models are supported
directly -- SHAP's TreeExplainer/LinearExplainer are exact and cheap for
those. Prophet already ships its own additive decomposition (trend +
seasonality + regressors) via `.predict()`, which is the more natural
explanation for that model rather than forcing it through SHAP's much
slower model-agnostic KernelExplainer.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.ml.models.base import ForecastModel

TREE_MODEL_NAMES = {"random_forest", "xgboost"}
LINEAR_MODEL_NAMES = {"linear_regression"}


@dataclass
class FeatureContribution:
    feature: str
    value: float
    contribution: float


@dataclass
class ForecastExplanation:
    baseline: float
    contributions: list[FeatureContribution]
    predicted_total: float


def explain_prediction(
    model: ForecastModel,
    row: pd.DataFrame,
    background: pd.DataFrame,
) -> ForecastExplanation:
    """Explains a single-row prediction. `row` and `background` must share columns."""
    if not model.is_fitted:
        raise ValueError("Model must be fit before it can be explained")

    import shap

    native = model.native_model
    if native is None:
        raise ValueError(f"'{model.name}' has no explainable native estimator (e.g. Prophet/LSTM)")

    if model.name in TREE_MODEL_NAMES:
        explainer = shap.TreeExplainer(native)
        shap_values = explainer.shap_values(row)
        base_value = explainer.expected_value
    elif model.name in LINEAR_MODEL_NAMES:
        explainer = shap.LinearExplainer(native, background)
        shap_values = explainer.shap_values(row)
        base_value = explainer.expected_value
    else:
        raise ValueError(f"SHAP explanation not supported for model '{model.name}'")

    # shap_values comes back shaped (1, n_features) for a single row; some
    # explainer/library version combos return a list, so normalize both.
    values = shap_values[0] if hasattr(shap_values, "__len__") and len(shap_values) == 1 else shap_values
    base = float(base_value[0]) if hasattr(base_value, "__len__") else float(base_value)

    contributions = [
        FeatureContribution(feature=col, value=float(row.iloc[0][col]), contribution=float(values[i]))
        for i, col in enumerate(row.columns)
    ]
    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)

    predicted_total = base + sum(c.contribution for c in contributions)

    return ForecastExplanation(baseline=base, contributions=contributions, predicted_total=predicted_total)
