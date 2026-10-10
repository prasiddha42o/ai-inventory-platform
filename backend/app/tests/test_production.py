import pickle
import uuid

import numpy as np
import pandas as pd
import pytest

from app.features.pipeline import build_feature_matrix
from app.ml import artifacts, production
from app.ml.artifacts import fit_artifact, load_artifact
from app.ml.data_loading import NON_FEATURE_COLUMNS
from app.ml.production import fit_and_forecast, residual_interval
from app.ml.targets import add_horizon_target, horizon_target_column

HORIZON = 7


@pytest.fixture
def frames():
    rng = np.random.default_rng(3)
    n = 180
    raw = pd.DataFrame(
        {
            "record_date": pd.date_range("2026-01-01", periods=n, freq="D"),
            "quantity_sold": 20 + 10 * (np.arange(n) % 7 == 5) + rng.integers(0, 3, n),
            "unit_price": 5.0,
        }
    )
    featured = build_feature_matrix(raw).dropna()
    columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
    target = horizon_target_column(HORIZON)
    return featured, add_horizon_target(featured, HORIZON).dropna(subset=[target]), columns, target


@pytest.fixture
def forecast(frames, monkeypatch, tmp_path):
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", tmp_path)
    featured, target_frame, columns, target = frames

    def run(model_name, residuals=(-5.0, 0.0, 5.0)):
        ids = uuid.uuid4(), uuid.uuid4()
        result = fit_and_forecast(
            model_name, featured, target_frame, columns, target, HORIZON, 30, list(residuals), *ids
        )
        return result, load_artifact(*ids)

    return run


class TestFitAndForecast:
    def test_direct_model_spreads_its_total_and_saves_the_artifact(self, forecast):
        result, artifact = forecast("linear_regression")
        assert len(result.daily) == HORIZON
        assert len(set(result.daily)) == 1
        assert 120 < sum(result.daily) < 200  # ~157/week by construction
        assert artifact.model_name == "linear_regression"

    def test_seasonal_naive_winner_repeats_the_last_observed_week(self, forecast, frames):
        # a baseline can win; it must be fit on daily demand, not on the
        # cumulative target the direct models use
        result, _ = forecast("seasonal_naive")
        assert result.daily == frames[0]["quantity_sold"].tail(7).astype(float).tolist()

    def test_moving_average_winner_is_on_a_daily_scale(self, forecast, frames):
        result, _ = forecast("moving_average")
        assert result.daily[0] == pytest.approx(frames[0]["quantity_sold"].tail(7).mean())

    def test_prophet_keeps_its_daily_shape(self, forecast):
        # also the check that Prophet's Stan backend is installed and working
        result, _ = forecast("prophet")
        assert max(result.daily) - min(result.daily) > 5  # the weekly spike
        assert all(lo <= p <= hi for lo, p, hi in zip(result.lower, result.daily, result.upper))

    def test_interval_brackets_every_day(self, forecast):
        result, _ = forecast("seasonal_naive")
        assert all(lo <= p <= hi for lo, p, hi in zip(result.lower, result.daily, result.upper))

    def test_no_interval_without_residual_history(self, forecast):
        result, _ = forecast("moving_average", residuals=[1.0])
        assert result.lower is None and result.upper is None

    def test_runs_in_a_spawned_process(self, frames, tmp_path):
        featured, target_frame, columns, target = frames
        job_id, product_id = uuid.uuid4(), uuid.uuid4()
        try:
            result = production.run_isolated(
                model_name="moving_average", featured=featured, target_frame=target_frame,
                feature_columns=columns, target_column=target, horizon=HORIZON, min_train_size=30,
                residuals=[], job_id=job_id, product_id=product_id,
            )
            assert len(result.daily) == HORIZON
        finally:
            (artifacts.ARTIFACT_DIR / f"{job_id}_{product_id}.pkl").unlink(missing_ok=True)


class TestResidualInterval:
    def test_biased_residuals_still_include_the_point(self):
        lower, upper = residual_interval([10.0] * 7, [70.0, 77.0, 84.0])  # always over-predicts
        assert all(lo <= 10.0 <= hi for lo, hi in zip(lower, upper))

    def test_lower_bound_is_never_negative(self):
        lower, _ = residual_interval([1.0] * 7, [-100.0, 100.0])
        assert min(lower) == 0.0


# A child process: pytest's own process has usually loaded xgboost/sklearn by
# now, and torch alongside them can deadlock (see app.ml.bench).
def _lstm_round_trip() -> bool:
    frame = pd.DataFrame(
        {"record_date": pd.date_range("2026-01-01", periods=60), "quantity_sold": np.arange(60) % 7 + 10.0}
    )
    artifact = fit_artifact("pytorch_lstm", frame, frame["quantity_sold"], [], {"epochs": 2, "hidden_size": 16})
    restored = pickle.loads(pickle.dumps(artifact))
    return bool(np.allclose(artifact.predict(frame.tail(5)), restored.predict(frame.tail(5))))


def test_lstm_artifact_survives_pickling():
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as executor:
        assert executor.submit(_lstm_round_trip).result(timeout=120)
