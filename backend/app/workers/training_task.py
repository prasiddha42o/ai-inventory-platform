"""Celery task that runs a full benchmarking job for one training_jobs row.

Flow: load the workspace's sales history -> build features per product ->
benchmark the requested candidate models via rolling CV -> persist the
winning model's forecast + a metrics summary back onto the job row.

Every model now predicts one number per product: cumulative demand over the
next `horizon` days from today (app.ml.targets), not `horizon` separate
daily values -- see that module's docstring for why. ForecastResult is still
a per-day table (the dashboard/DemandTrendChart consume it that way), so the
single predicted total is spread evenly across `horizon` ForecastResult rows.
That's a deliberate display-only simplification, not a claim that demand is
flat day to day -- app.inventory only ever reads the total back out via
sum()/mean() over these rows, so the even split doesn't distort the numbers
that actually drive reordering, only the shape of the daily chart line.

confidence_lower/upper are populated too: Prophet gets its own native,
day-varying uncertainty interval (it's the one model here that actually
estimates one); everyone else gets an empirical interval built from that
model's own CV residuals (5th/95th percentile, converted from the
horizon-cumulative residual scale down to a per-day figure the same way the
point forecast is). Both are None when there's not enough residual history
to compute one -- persisted as NULL, not a fabricated zero-width interval.

After a winner is picked, app.ml.tuning runs a short Optuna search over
*that model's own* hyperparameter space (scoped to one fold, not the full
CV set -- see that module's docstring) before the final production fit, and
the chosen hyperparameters are persisted onto metrics_summary as
`tuned_hyperparameters` for visibility. {} for a model with no search space
defined there (e.g. linear_regression) -- the winner just keeps its
defaults.

The winner's production fit is done through app.ml.artifacts.fit_artifact
rather than a bare ForecastModel.fit -- persists the fitted estimator plus
its imputer/scaler and feature list as one artifact (save_artifact), so
app.api.routes.predictions can reuse it instead of retraining from scratch
on every ad-hoc prediction request.
"""
from __future__ import annotations

import logging
import statistics
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from math import sqrt

import numpy as np
import pandas as pd
from sqlalchemy import select

from app.db.session import SessionLocal
from app.features.future_frame import build_forecast_origin_row
from app.features.pipeline import build_feature_matrix
from app.ml.artifacts import fit_artifact, save_artifact
from app.ml.bench import benchmark_models, pick_best_model
from app.ml.data_loading import NON_FEATURE_COLUMNS, load_sales_frame
from app.ml.targets import add_horizon_target, horizon_target_column
from app.ml.tracking import log_job_summary, log_model_result
from app.ml.tuning import innermost_fold, tune_hyperparameters
from app.models.forecast_result import ForecastResult
from app.models.product import Product
from app.models.training_job import TrainingJob, TrainingJobStatus
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


def _try(fn, *args, **kwargs) -> None:
    """Best-effort call for MLflow logging: a tracking server outage shouldn't fail a training job."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("MLflow logging call failed (job continues): %s", exc)


@contextmanager
def _optional_mlflow_run(run_name: str, tags: dict):
    try:
        from app.ml.tracking import mlflow_run

        with mlflow_run(run_name=run_name, tags=tags):
            yield
    except Exception as exc:
        logger.warning("Could not start MLflow run (job continues without tracking): %s", exc)
        yield


def _most_common_model(per_product_summaries: dict) -> str | None:
    """The job-level `best_model_name` summarizes across products: whichever model
    won for the most SKUs, since a single job can span many products that each
    pick a different winner."""
    if not per_product_summaries:
        return None
    counts: dict[str, int] = {}
    for summary in per_product_summaries.values():
        counts[summary["best_model"]] = counts.get(summary["best_model"], 0) + 1
    return max(counts, key=counts.get)


@celery_app.task(name="workers.run_training_job", bind=True)
def run_training_job(self, job_id: str, horizon: int = 7, min_train_size: int = 30) -> dict:
    db = SessionLocal()
    try:
        job = db.get(TrainingJob, uuid.UUID(job_id))
        if job is None:
            return {"ok": False, "error": "job not found"}

        job.status = TrainingJobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        products = db.scalars(select(Product).where(Product.user_id == job.user_id)).all()
        per_product_summaries = {}

        with _optional_mlflow_run(run_name=f"job-{job_id}", tags={"user_id": str(job.user_id)}):
            target_col = horizon_target_column(horizon)

            for product in products:
                raw = load_sales_frame(db, product.id)
                if len(raw) < min_train_size + horizon:
                    continue  # not enough history yet for this SKU -- skip, don't fail the whole job

                # Feature frame keeps every row with valid features, including
                # the most recent one -- that last row is the forecast origin
                # and has no target yet (there's no future to sum), so it
                # must not be dropped for lacking one. The target frame is a
                # separate, shorter view used only for training/CV: its
                # trailing `horizon` rows lack a complete future window and
                # are dropped by add_horizon_target + this dropna.
                featured = build_feature_matrix(raw).dropna()
                feature_columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
                if len(featured) < min_train_size + horizon:
                    continue

                target_frame = add_horizon_target(featured, horizon).dropna(subset=[target_col])

                results = benchmark_models(
                    target_frame,
                    model_names=list(job.selected_models),
                    feature_columns=feature_columns,
                    target_column=target_col,
                    horizon=horizon,
                    min_train_size=min_train_size,
                )
                best = pick_best_model(results)
                if best is None:
                    continue

                for result in results:
                    if result.fold_metrics:
                        _try(log_model_result, result.model_name, {}, result.mean_metrics)

                # residuals are signed (predicted - actual) errors on the
                # *horizon-cumulative* target; dividing by sqrt(horizon)
                # converts that into a per-day sigma_d under an i.i.d.-daily-
                # error assumption, so app.inventory.optimisation.safety_stock
                # (which applies its own sqrt(lead_time_days) scaling) isn't
                # handed a figure that already bakes in this horizon.
                residual_std = None
                if len(best.residuals) > 1:
                    residual_std = statistics.pstdev(best.residuals) / sqrt(horizon)

                # Optuna search over the *winner's* own hyperparameter space,
                # scoped to the single most recent CV fold rather than the
                # full set bench.py already evaluated (see app.ml.tuning's
                # module docstring for why). {} for a model outside
                # app.ml.tuning.TUNABLE_MODELS -- no study is started, and
                # the winner keeps its default hyperparameters unchanged.
                tuned_params: dict = {}
                fold = innermost_fold(target_frame, horizon=horizon, min_train_size=min_train_size)
                if fold is not None:
                    tuned_params = tune_hyperparameters(best.model_name, fold, feature_columns, target_col)

                per_product_summaries[str(product.id)] = {
                    "best_model": best.model_name,
                    "metrics": best.mean_metrics,
                    "residual_std": residual_std,
                    "tuned_hyperparameters": tuned_params,
                    # every candidate model's mean metrics (incl. baselines,
                    # which always run -- app.ml.bench.BASELINE_MODELS), not
                    # just the winner's, so the frontend can render a full
                    # leaderboard rather than only ever seeing one row.
                    "leaderboard": [
                        {"model_name": r.model_name, "metrics": r.mean_metrics, "folds": len(r.fold_metrics)}
                        for r in results
                        if r.fold_metrics
                    ],
                }

                # per-day confidence bounds, filled in below by whichever
                # branch runs; None means "no interval available" (persisted
                # as NULL), not zero-width.
                lower_per_day: list[float | None] = [None] * horizon
                upper_per_day: list[float | None] = [None] * horizon

                if best.model_name in ("prophet", "pytorch_lstm"):
                    artifact = fit_artifact(
                        best.model_name, featured, featured["quantity_sold"], feature_columns, tuned_params
                    )
                    origin_row = featured.iloc[[-1]]
                    future_dates = pd.date_range(
                        start=origin_row["record_date"].iloc[0] + pd.Timedelta(days=1),
                        periods=horizon,
                        freq="D",
                    )
                    future_frame = pd.DataFrame({"record_date": future_dates})
                    predicted_total = float(np.sum(artifact.predict(future_frame)))

                    if best.model_name == "prophet":
                        # Prophet's own additive-model uncertainty intervals
                        # -- day-varying, unlike the flat per-day point
                        # forecast below (see this module's docstring); more
                        # informative than forcing them onto the same flat
                        # split, since Prophet actually models day-to-day
                        # uncertainty and there's no reason to throw that away.
                        intervals = artifact.estimator.predict_with_intervals(future_frame)
                        lower_per_day = [max(0.0, float(v)) for v in intervals["yhat_lower"]]
                        upper_per_day = [max(0.0, float(v)) for v in intervals["yhat_upper"]]
                else:
                    # Fit on target_frame, not featured: target_frame's rows
                    # are the ones with a complete target (a strict prefix of
                    # featured, per add_horizon_target's trailing-NaN dropna
                    # above) -- pulling X and y from different-length frames
                    # would silently misalign them.
                    artifact = fit_artifact(
                        best.model_name, target_frame, target_frame[target_col], feature_columns, tuned_params
                    )
                    origin_row = build_forecast_origin_row(featured, feature_columns)
                    predicted_total = float(artifact.predict(origin_row)[0])

                save_artifact(artifact, job.id, product.id)

                if best.model_name != "prophet" and len(best.residuals) >= 2:
                    # Empirical prediction interval from this model's own CV
                    # residuals (predicted - actual, horizon-cumulative --
                    # app.ml.bench). actual = predicted - residual, so the
                    # 95th residual percentile (largest over-prediction)
                    # gives the *lower* bound on actual, and vice versa.
                    residuals_arr = np.array(best.residuals)
                    lower_total = predicted_total - float(np.percentile(residuals_arr, 95))
                    upper_total = predicted_total - float(np.percentile(residuals_arr, 5))
                    lower_total, upper_total = min(lower_total, upper_total), max(lower_total, upper_total)
                    lower_total = max(0.0, lower_total)
                    lower_per_day = [lower_total / horizon] * horizon
                    upper_per_day = [upper_total / horizon] * horizon

                # ForecastResult is a per-day table; spread the single
                # horizon total evenly across `horizon` days starting
                # tomorrow. See this module's docstring for why that's an
                # acceptable simplification here.
                per_day = predicted_total / horizon
                origin_date = featured["record_date"].iloc[-1]
                for day_offset in range(1, horizon + 1):
                    forecast_date = origin_date + pd.Timedelta(days=day_offset)
                    idx = day_offset - 1
                    db.add(
                        ForecastResult(
                            job_id=job.id,
                            product_id=product.id,
                            forecast_date=forecast_date.date(),
                            predicted_quantity=round(per_day, 2),
                            confidence_lower=round(lower_per_day[idx], 2) if lower_per_day[idx] is not None else None,
                            confidence_upper=round(upper_per_day[idx], 2) if upper_per_day[idx] is not None else None,
                            model_used=best.model_name,
                        )
                    )

            best_model_name = _most_common_model(per_product_summaries)
            _try(log_job_summary, job_id, best_model_name, per_product_summaries)

        job.status = TrainingJobStatus.COMPLETED
        job.completed_at = datetime.now(timezone.utc)
        job.metrics_summary = per_product_summaries
        job.best_model_name = best_model_name
        db.commit()

        return {"ok": True, "products_forecasted": len(per_product_summaries)}

    except Exception as exc:
        db.rollback()
        job = db.get(TrainingJob, uuid.UUID(job_id))
        if job is not None:
            job.status = TrainingJobStatus.FAILED
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        raise
    finally:
        db.close()
