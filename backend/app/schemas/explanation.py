import uuid

from pydantic import BaseModel, ConfigDict


class FeatureContributionOut(BaseModel):
    feature: str
    value: float
    contribution: float


class ForecastExplanationResponse(BaseModel):
    # see forecast.py's ForecastResultRead for why protected_namespaces=() is needed here
    model_config = ConfigDict(protected_namespaces=())

    product_id: uuid.UUID
    model_used: str
    horizon_days: int  # baseline, contributions and predicted_total cover this many days
    baseline: float
    predicted_total: float
    contributions: list[FeatureContributionOut]
