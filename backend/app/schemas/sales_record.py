import uuid
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class SalesRecordBase(BaseModel):
    record_date: date
    quantity_sold: int
    unit_price: Decimal
    is_promotion: bool = False
    discount_percentage: Decimal = Decimal("0.00")
    is_holiday: bool = False
    weather_condition: str | None = None
    temperature_celsius: Decimal | None = None


class SalesRecordCreate(SalesRecordBase):
    product_id: uuid.UUID


class SalesRecordRead(SalesRecordBase):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    product_id: uuid.UUID
    revenue: Decimal
