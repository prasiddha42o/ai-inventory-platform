import uuid

from pydantic import BaseModel


class FeatureContributionOut(BaseModel):
    feature: str
    value: float
    contribution: float


class ForecastExplanationResponse(BaseModel):
    product_id: uuid.UUID
    model_used: str
    baseline: float
    predicted_total: float
    contributions: list[FeatureContributionOut]
