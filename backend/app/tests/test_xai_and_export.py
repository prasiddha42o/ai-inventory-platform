import io
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.responses import Response

from app.api.routes.export import _attachment
from app.export.report_export import (
    ForecastRow,
    RecommendationSummary,
    export_forecast_csv,
    export_forecast_excel,
    export_summary_pdf,
)
from app.ml import artifacts
from app.ml.artifacts import fit_artifact, load_artifact
from app.ml.tuning import DEFAULTS, recent_folds, tune_hyperparameters
from app.xai.shap_explainer import explain_prediction


@pytest.mark.parametrize("model", ["linear_regression", "random_forest", "xgboost"])
def test_explanation_adds_up_to_the_artifacts_own_prediction(model):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"price": rng.uniform(1, 5, 120), "promo_active": rng.integers(0, 2, 120)})
    y = 100 - 8 * X["price"] + 25 * X["promo_active"]
    artifact = fit_artifact(model, X, y, list(X.columns))
    row = X.iloc[[-1]].astype(float)
    explanation = explain_prediction(
        artifact.estimator, artifact.transform(row), artifact.transform(X.head(30)), display=row
    )
    assert explanation.predicted_total == pytest.approx(float(artifact.predict(row)[0]), rel=1e-3)
    shown = {c.feature: c.value for c in explanation.contributions}
    assert shown["price"] == pytest.approx(row["price"].iloc[0])  # original units, not scaled


def test_unreadable_artifact_is_treated_as_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", tmp_path)
    (tmp_path / "a_b.pkl").write_bytes(b"not a pickle")
    assert load_artifact("a", "b") is None


class TestTuning:
    def test_search_includes_the_defaults_and_needs_folds(self):
        assert tune_hyperparameters("random_forest", [], [], "y") == {}
        assert tune_hyperparameters("linear_regression", [object()], [], "y") == {}
        assert set(DEFAULTS["xgboost"]) == {"n_estimators", "max_depth", "learning_rate"}

    def test_uses_several_recent_folds(self):
        df = pd.DataFrame({"record_date": pd.date_range("2026-01-01", periods=100), "quantity_sold": 1.0})
        folds = recent_folds(df, horizon=7, min_train_size=30)
        assert len(folds) == 3
        assert folds[-1].test["record_date"].max() > pd.Timestamp("2026-04-03")


ROWS = [ForecastRow(date(2026, 1, 1), 5.0, "xgboost", 3.0, 8.0), ForecastRow(date(2026, 1, 2), 5.0, "xgboost")]


def summary(name="Widget", sku="W-1"):
    return RecommendationSummary(name, sku, 1, 2, 3, 4, "OPTIMAL")


class TestExport:
    def test_csv_includes_bounds(self):
        lines = export_forecast_csv(ROWS).decode().splitlines()
        assert lines[1] == "2026-01-01,5.0,3.0,8.0,xgboost"
        assert lines[2] == "2026-01-02,5.0,,,xgboost"

    def test_excel_never_turns_a_name_into_a_formula(self):
        from openpyxl import load_workbook

        sheet = load_workbook(io.BytesIO(export_forecast_excel(ROWS, summary("=1+1", "=cmd"))))["Recommendation"]
        assert (sheet["B2"].value, sheet["B2"].data_type) == ("=1+1", "s")
        assert sheet["B3"].data_type == "s"

    @pytest.mark.parametrize("name", ["Nuts & <b>Bolts", "</para>", "Widget"])
    def test_pdf_survives_markup_in_names(self, name):
        assert export_summary_pdf(summary(name), ROWS).startswith(b"%PDF")

    @pytest.mark.parametrize("sku", ["牛乳", 'a"b', "x\r\nSet-Cookie: y", "SKU-1"])
    def test_filename_header_is_always_valid(self, sku):
        headers = _attachment(SimpleNamespace(sku=sku), "forecast.csv")
        Response(b"", headers=headers)
        value = headers["Content-Disposition"]
        assert "\r" not in value and "\n" not in value and value.count('"') == 2
