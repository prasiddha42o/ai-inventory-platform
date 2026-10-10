import contextlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api.routes.training import create_training_job
from app.ml import bench, tracking
from app.models.training_job import TrainingJobStatus
from app.schemas.training import TrainingJobCreate
from app.workers import training_task
from app.workers.celery_app import celery_app


class TestCeleryWiring:
    def test_worker_imports_register_the_training_task(self):
        # not celery_app.tasks: importing training_task above already put it there
        assert "app.workers.training_task" in celery_app.conf.include

    def test_app_stays_importable_after_celery_removes_the_working_directory(self):
        # the `celery` command puts it on sys.path only while loading the app;
        # training subprocesses spawn long after
        root = Path(training_task.__file__).resolve().parents[2]
        script = (
            f"import sys; sys.path.insert(0, {str(root)!r}); import app.workers.celery_app; "
            f"sys.path.remove({str(root)!r}); assert {str(root)!r} in sys.path"
        )
        subprocess.run([sys.executable, "-c", script], check=True, cwd="/")

    def test_pool_can_spawn_training_subprocesses(self):
        assert celery_app.conf.worker_pool == "threads"


class TestOptionalMlflowRun:
    def test_body_exception_propagates_unchanged(self, monkeypatch):
        monkeypatch.setattr(tracking, "mlflow_run", lambda **_: contextlib.nullcontext())
        with pytest.raises(ValueError, match="real cause"):
            with training_task._optional_mlflow_run("run", {}):
                raise ValueError("real cause")

    def test_unreachable_server_disables_tracking(self, monkeypatch):
        @contextlib.contextmanager
        def unreachable(**_):
            raise ConnectionError("no server")
            yield

        monkeypatch.setattr(tracking, "mlflow_run", unreachable)
        with training_task._optional_mlflow_run("run", {}) as active:
            assert active is False


class _FakeSession:
    def scalar(self, _): return None
    def add(self, obj): self.added = obj
    def commit(self): pass
    def refresh(self, obj): pass


class TestCreateTrainingJob:
    def test_broker_outage_fails_the_job_and_returns_503(self, monkeypatch):
        def down(*_, **__):
            raise ConnectionError("broker down")

        monkeypatch.setattr(training_task.run_training_job, "delay", down)
        db = _FakeSession()
        with pytest.raises(HTTPException) as exc:
            create_training_job(
                TrainingJobCreate(selected_models=["xgboost"]), db=db, current_user=SimpleNamespace(id=None)
            )
        assert exc.value.status_code == 503
        assert db.added.status == TrainingJobStatus.FAILED

    @pytest.mark.parametrize(
        "payload",
        [
            {"selected_models": []},
            {"selected_models": ["gpt"]},
            {"selected_models": ["xgboost"], "horizon": 0},
            {"selected_models": ["xgboost"], "min_train_size": 1},
        ],
    )
    def test_rejects_invalid_requests(self, payload):
        with pytest.raises(ValidationError):
            TrainingJobCreate(**payload)

    def test_duplicate_models_collapse(self):
        assert TrainingJobCreate(selected_models=["xgboost", "xgboost"]).selected_models == ["xgboost"]


class TestForecastProduct:
    def test_short_history_says_why(self, monkeypatch):
        monkeypatch.setattr(training_task, "load_sales_frame", lambda *_: pd.DataFrame(index=range(10)))
        with pytest.raises(training_task._SkipProduct, match="needs at least 51 days of sales, has 10"):
            training_task._forecast_product(None, None, SimpleNamespace(id=1), 7, 30, False)


def _crash_one_model(model_name, *args):
    if model_name == "linear_regression":
        os._exit(1)
    return {"ok": True, "metrics": {"rmse": 1.0}, "residuals": [0.0]}


def test_a_crashed_training_process_only_costs_its_own_model(monkeypatch):
    monkeypatch.setattr(bench, "_train_and_evaluate_fold", _crash_one_model)
    n = 40
    df = pd.DataFrame(
        {"record_date": pd.date_range("2026-01-01", periods=n), "quantity_sold": np.ones(n), "y_h7": np.ones(n)}
    )
    results = bench.benchmark_models(df, ["linear_regression"], [], "y_h7", horizon=7, min_train_size=33, max_workers=1)
    by_name = {r.model_name: r for r in results}
    assert by_name["linear_regression"].error == "training process crashed"
    assert by_name["seasonal_naive"].fold_metrics
    assert by_name["moving_average"].fold_metrics
