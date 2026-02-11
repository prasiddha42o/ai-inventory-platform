"""Row-level validation applied after column mapping + cleaning, before insert."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class RowValidationResult:
    valid_rows: pd.DataFrame
    rejected_count: int
    rejected_reasons: list[str] = field(default_factory=list)


def validate_rows(df: pd.DataFrame) -> RowValidationResult:
    reasons: list[str] = []
    mask_valid = pd.Series(True, index=df.index)

    if "record_date" in df.columns:
        parsed = pd.to_datetime(df["record_date"], errors="coerce")
        bad_dates = parsed.isna()
        if bad_dates.any():
            reasons.append(f"{int(bad_dates.sum())} row(s) with unparseable record_date")
        mask_valid &= ~bad_dates
        df = df.assign(record_date=parsed)

    if "quantity_sold" in df.columns:
        qty = pd.to_numeric(df["quantity_sold"], errors="coerce")
        bad_qty = qty.isna() | (qty < 0)
        if bad_qty.any():
            reasons.append(f"{int(bad_qty.sum())} row(s) with invalid/negative quantity_sold")
        mask_valid &= ~bad_qty

    if "unit_price" in df.columns:
        price = pd.to_numeric(df["unit_price"], errors="coerce")
        bad_price = price.isna() | (price < 0)
        if bad_price.any():
            reasons.append(f"{int(bad_price.sum())} row(s) with invalid/negative unit_price")
        mask_valid &= ~bad_price

    if "_is_outlier" in df.columns:
        # outliers are flagged, not silently dropped -- surface them but keep them out
        # of the auto-committed set so a human can review before they hit the DB.
        n_outliers = int(df["_is_outlier"].sum())
        if n_outliers:
            reasons.append(f"{n_outliers} row(s) flagged as statistical outliers (excluded, needs review)")
        mask_valid &= ~df["_is_outlier"]

    valid = df[mask_valid].drop(columns=["_is_outlier"], errors="ignore")
    rejected = int((~mask_valid).sum())

    return RowValidationResult(valid_rows=valid, rejected_count=rejected, rejected_reasons=reasons)
