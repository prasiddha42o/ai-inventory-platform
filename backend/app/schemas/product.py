import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.fields import Label, LeadTimeDays, Money, Stock


class ProductBase(BaseModel):
    sku: str
    name: str
    category: str | None = None
    brand: str | None = None
    supplier: str | None = None
    purchase_price: Decimal
    selling_price: Decimal
    current_stock: int = 0
    min_stock: int = 10
    max_stock: int = 500
    lead_time_days: int = 7
    unit: str = "units"


class ProductCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    sku: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=255)
    category: Label | None = None
    brand: Label | None = None
    supplier: Label | None = None
    purchase_price: Money
    selling_price: Money
    current_stock: Stock = 0
    min_stock: Stock = 10
    max_stock: Stock = 500
    lead_time_days: LeadTimeDays = 7
    unit: str = Field(default="units", min_length=1, max_length=32)


class ProductUpdate(BaseModel):
    """Only the fields sent are changed; null clears the optional ones."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=255)
    category: Label | None = None
    brand: Label | None = None
    supplier: Label | None = None
    purchase_price: Money | None = None
    selling_price: Money | None = None
    current_stock: Stock | None = None
    min_stock: Stock | None = None
    max_stock: Stock | None = None
    lead_time_days: LeadTimeDays | None = None
    unit: str | None = Field(default=None, min_length=1, max_length=32)

    @model_validator(mode="after")
    def _required_fields_stay_set(self) -> "ProductUpdate":
        clearable = {"category", "brand", "supplier"}
        nulled = sorted(f for f in self.model_fields_set - clearable if getattr(self, f) is None)
        if nulled:
            raise ValueError(f"Cannot be null: {', '.join(nulled)}")
        return self


class ProductRead(ProductBase):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    created_at: datetime
