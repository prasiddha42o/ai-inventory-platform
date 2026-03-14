import uuid
from datetime import date

from pydantic import BaseModel, ConfigDict


class ForecastResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    forecast_date: date
    predicted_quantity: float
    confidence_lower: float | None
    confidence_upper: float | None
    model_used: str
