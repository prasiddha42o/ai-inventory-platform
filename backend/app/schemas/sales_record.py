import uuid
from datetime import date, timedelta
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.fields import Money, Percentage, Stock, Temperature


class SalesRecordBase(BaseModel):
    record_date: date
    quantity_sold: int
    unit_price: Decimal
    is_promotion: bool = False
    discount_percentage: Decimal = Decimal("0.00")
    is_holiday: bool = False
    weather_condition: str | None = None
    temperature_celsius: Decimal | None = None


class SalesRecordCreate(BaseModel):
    product_id: uuid.UUID
    record_date: date = Field(ge=date(2000, 1, 1))
    quantity_sold: Stock
    unit_price: Money
    is_promotion: bool = False
    discount_percentage: Percentage = Decimal("0.00")
    is_holiday: bool = False
    weather_condition: str | None = Field(default=None, max_length=50)
    temperature_celsius: Temperature | None = None

    @model_validator(mode="after")
    def _plausible(self) -> "SalesRecordCreate":
        # a day of slack: "today" may already be tomorrow where the user is
        if self.record_date > date.today() + timedelta(days=1):
            raise ValueError("record_date cannot be in the future")
        if self.quantity_sold * self.unit_price >= Decimal(10) ** 10:  # revenue is Numeric(12, 2)
            raise ValueError("quantity_sold * unit_price is too large")
        return self


class SalesRecordRead(SalesRecordBase):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    product_id: uuid.UUID
    revenue: Decimal
