"""Shared helper for pulling a product's sales history into a feature-ready DataFrame.

Used by both the async training task and the on-demand explanation endpoint,
so it lives here rather than as a private helper duplicated in one of them.
"""
from __future__ import annotations

import uuid

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.features.lag_features import DEFAULT_LAGS
from app.features.pipeline import build_feature_matrix
from app.features.time_features import FIXED_HOLIDAYS_MMDD
from app.models.sales_record import SalesRecord

ALWAYS_ON_LAGS = (1, 7)
# build_feature_matrix's `lead` for the direct horizon target, which starts the
# day after the origin: the origin day's own demand is known
HORIZON_LEAD = 0

NON_FEATURE_COLUMNS = {
    "record_date",
    "quantity_sold",
    "id",
    "product_id",
    # raw columns superseded by an engineered equivalent from
    # app.features.business_features -- left in the DataFrame for cleaning/
    # validation to see, but excluded from what actually reaches a model.
    # weather_condition is the one that *must* be excluded: it's a raw
    # string and sklearn/xgboost can't fit against it at all (crashes on
    # `astype` rather than just ignoring it), which only shows up once a
    # product's sales history actually has weather data -- easy to miss in
    # synthetic tests that don't include it.
    "weather_condition",  # -> weather_code
    "is_promotion",  # -> promo_active (duplicate signal, bool vs int)
    "temperature_celsius",  # -> temp (exact duplicate)
}


def load_sales_frame(db: Session, product_id: uuid.UUID) -> pd.DataFrame:
    stmt = select(SalesRecord).where(SalesRecord.product_id == product_id).order_by(SalesRecord.record_date)
    records = db.scalars(stmt).all()
    frame = pd.DataFrame(
        [
            {
                "record_date": r.record_date,
                "quantity_sold": r.quantity_sold,
                "unit_price": float(r.unit_price),
                "is_promotion": r.is_promotion,
                "discount_percentage": float(r.discount_percentage or 0),
                "is_holiday": r.is_holiday,
                "weather_condition": r.weather_condition,
                "temperature_celsius": float(r.temperature_celsius) if r.temperature_celsius is not None else None,
            }
            for r in records
        ]
    )
    return fill_calendar(frame)


def fill_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day between the first and last record.

    Lags and rolling windows are positional, so a missing day would silently
    shift every one of them. A day with no record counts as no sales and no
    promotion; price and weather carry over from the day before.
    """
    if df.empty:
        return df

    df = df.assign(record_date=pd.to_datetime(df["record_date"])).set_index("record_date").sort_index()
    calendar = pd.date_range(df.index[0], df.index[-1], freq="D", name="record_date")
    missing = calendar.difference(df.index)
    if len(missing):
        df = df.reindex(calendar)
        df.loc[missing, "quantity_sold"] = 0
        df.loc[missing, "is_promotion"] = False
        df.loc[missing, "discount_percentage"] = 0.0
        df.loc[missing, "is_holiday"] = missing.strftime("%m-%d").isin(FIXED_HOLIDAYS_MMDD)
        for column in ("unit_price", "weather_condition", "temperature_celsius"):
            df[column] = df[column].ffill()
        df = df.astype({"quantity_sold": int, "is_promotion": bool, "is_holiday": bool})
    return df.reset_index()


def min_history_days(horizon: int, min_train_size: int) -> int:
    """Feature warm-up + the shortest training window + two CV folds, since one
    fold's error says nothing about how much the error varies."""
    return max(ALWAYS_ON_LAGS) + min_train_size + 2 * horizon


def prepare_features(raw: pd.DataFrame, min_rows: int = 0, lead: int = 1) -> tuple[pd.DataFrame, list[str]]:
    """Feature matrix with the warm-up rows removed, and its feature columns.

    Every lag costs that many leading rows, so a long lag is only used once
    there's three times as much history as it looks back over. And a covariate
    this product doesn't have (say, no temperature recorded) is left out,
    rather than its blanks disqualifying every row.
    """
    raw = raw.copy()
    if "temperature_celsius" in raw:
        temperature = pd.to_numeric(raw["temperature_celsius"])
        if temperature.isna().all():
            raw = raw.drop(columns="temperature_celsius")
        else:
            raw["temperature_celsius"] = temperature.ffill().bfill()

    lags = tuple(
        lag
        for lag in DEFAULT_LAGS
        if lag in ALWAYS_ON_LAGS or (lag * 3 <= len(raw) and len(raw) - lag >= min_rows)
    )
    featured = build_feature_matrix(raw, lags=lags, lead=lead)
    columns = [c for c in featured.columns if c not in NON_FEATURE_COLUMNS]
    return featured.dropna(subset=columns), columns
