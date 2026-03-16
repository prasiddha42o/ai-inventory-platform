import uuid
from datetime import date

from pydantic import BaseModel, ConfigDict


class ForecastResultRead(BaseModel):
    # protected_namespaces=() -- `model_used` is our field name, not pydantic's
    # internal `model_*` namespace, but pydantic warns on the prefix collision
    # by default.
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: uuid.UUID
    forecast_date: date
    predicted_quantity: float
    confidence_lower: float | None
    confidence_upper: float | None
    model_used: str
