"""Decomposes one forecast into human-readable business-driver contributions.

Matches the PRD's worked example: a baseline (expected value over the
background sample) plus a signed contribution per feature that sums to the
model's actual prediction for that row.

    Baseline Demand (Mean): 500 units
    + Active Promotional Discount (15%): +45 units
    + Holiday Flag (Labor Day Weekend): +20 units
    ...
    Final Model Demand Prediction: 550 units

Only tree-based (Random Forest, XGBoost) and linear models go through actual
SHAP -- TreeExplainer/LinearExplainer are exact and cheap for those. Prophet
gets its own explanation function (explain_prophet_forecast) built from its
native additive decomposition (trend + seasonality + regressors) via
`.predict()`, not SHAP at all: forcing Prophet through SHAP's model-agnostic
KernelExplainer would be slow *and* approximate for a decomposition Prophet
already computes exactly as part of every prediction. LSTM has neither path
-- its forecast isn't attributable to individual feature values the way a
tabular row or Prophet's named components are (see app.api.routes.
explanations, which keeps returning its existing 400 for it, unchanged).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from app.ml.models.base import ForecastModel

TREE_MODEL_NAMES = {"random_forest", "xgboost"}
LINEAR_MODEL_NAMES = {"linear_regression"}
PROPHET_MODEL_NAME = "prophet"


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
    display: pd.DataFrame | None = None,
) -> ForecastExplanation:
    """Explains a single-row prediction. `row` and `background` must share
    columns and be in the model's own (scaled) input space; `display` is the
    same row in original units, for the reported feature values."""
    if not model.is_fitted:
        raise ValueError("Model must be fit before it can be explained")

    import shap

    display = row if display is None else display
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
        FeatureContribution(feature=col, value=float(display.iloc[0][col]), contribution=float(values[i]))
        for i, col in enumerate(row.columns)
    ]
    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)

    predicted_total = base + sum(c.contribution for c in contributions)

    return ForecastExplanation(baseline=base, contributions=contributions, predicted_total=predicted_total)


def explain_prophet_forecast(model: ForecastModel, dates: list[date]) -> ForecastExplanation:
    """Prophet's own additive decomposition, summed over `dates`: the trend as
    the baseline plus a signed contribution per seasonal/regressor term,
    adding up to Prophet's yhat.

    Not SHAP and not an approximation -- Prophet's forecast literally is these
    components added together (in the default additive mode used here).

    `value` and `contribution` are the same number: a Prophet component has no
    separate input value.
    """
    if model.name != PROPHET_MODEL_NAME:
        raise ValueError(f"explain_prophet_forecast only supports '{PROPHET_MODEL_NAME}', got '{model.name}'")
    if not model.is_fitted:
        raise ValueError("Model must be fit before it can be explained")

    native = model.native_model
    if native is None:
        raise ValueError("Prophet model has no fitted native estimator")

    forecast = native.predict(pd.DataFrame({"ds": pd.to_datetime(list(dates))}))

    names = [c for c in ("weekly", "yearly", "daily", "holidays") if c in forecast]
    names += [r for r in getattr(model, "_extra_regressors", []) if r in forecast]
    totals = {name: float(forecast[name].sum()) for name in names}
    contributions = [
        FeatureContribution(feature=name, value=total, contribution=total)
        for name, total in totals.items()
        if total != 0.0
    ]
    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)

    return ForecastExplanation(
        baseline=float(forecast["trend"].sum()),
        contributions=contributions,
        predicted_total=float(forecast["yhat"].sum()),
    )
