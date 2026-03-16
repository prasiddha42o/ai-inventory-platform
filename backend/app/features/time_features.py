"""Calendar/temporal covariates: DayOfWeek, Month, Quarter, HolidayFlag, IsWeekend."""
from __future__ import annotations

import pandas as pd

# US-centric fixed-date holidays are enough for a reference implementation;
# swap for the `holidays` package if per-country accuracy matters. Exported
# (not prefixed with _) so future_frame.py and the demo seed script can stay
# in sync with whatever set is used here rather than hand-duplicating it.
FIXED_HOLIDAYS_MMDD = {"01-01", "07-04", "12-25", "11-11", "09-01"}


def add_time_features(df: pd.DataFrame, date_column: str = "record_date") -> pd.DataFrame:
    df = df.copy()
    dates = pd.to_datetime(df[date_column])

    df["day_of_week"] = dates.dt.dayofweek  # 0=Monday
    df["month"] = dates.dt.month
    df["quarter"] = dates.dt.quarter
    df["is_weekend"] = dates.dt.dayofweek.isin([5, 6])

    if "is_holiday" not in df.columns:
        df["is_holiday"] = dates.dt.strftime("%m-%d").isin(FIXED_HOLIDAYS_MMDD)

    return df
