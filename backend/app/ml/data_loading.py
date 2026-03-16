"""Shared helper for pulling a product's sales history into a feature-ready DataFrame.

Used by both the async training task and the on-demand explanation endpoint,
so it lives here rather than as a private helper duplicated in one of them.
"""
from __future__ import annotations

import uuid

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.sales_record import SalesRecord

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
    return pd.DataFrame(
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
