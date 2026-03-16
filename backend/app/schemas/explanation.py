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
    baseline: float
    predicted_total: float
    contributions: list[FeatureContributionOut]
