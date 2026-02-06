import uuid
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class ProductBase(BaseModel):
    sku: str = Field(max_length=64)
    name: str = Field(max_length=255)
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


class ProductCreate(ProductBase):
    pass


class ProductUpdate(BaseModel):
    name: str | None = None
    category: str | None = None
    brand: str | None = None
    supplier: str | None = None
    purchase_price: Decimal | None = None
    selling_price: Decimal | None = None
    current_stock: int | None = None
    min_stock: int | None = None
    max_stock: int | None = None
    lead_time_days: int | None = None
    unit: str | None = None


class ProductRead(ProductBase):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    created_at: datetime
