"""Business-driver covariates: Price_Delta, Promo_Active, Temp, Weather_Code."""
from __future__ import annotations

import pandas as pd

_WEATHER_CODES = {"clear": 0, "cloudy": 1, "rain": 2, "snow": 3, "storm": 4, "unknown": -1}


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("record_date").copy()

    if "unit_price" in df.columns:
        df["price_delta"] = df["unit_price"].diff().fillna(0.0)

    if "is_promotion" in df.columns:
        df["promo_active"] = df["is_promotion"].astype(bool).astype(int)

    if "temperature_celsius" in df.columns:
        df["temp"] = df["temperature_celsius"]

    if "weather_condition" in df.columns:
        df["weather_code"] = (
            df["weather_condition"].fillna("unknown").str.lower().map(_WEATHER_CODES).fillna(-1).astype(int)
        )

    return df
