import uuid

from sqlalchemy import String, Numeric, Integer, Date, Boolean, ForeignKey, UniqueConstraint, CheckConstraint, Computed
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import UUID

from app.db.session import Base


class SalesRecord(Base):
    """One product's observed demand for a single calendar day."""

    __tablename__ = "sales_records"
    __table_args__ = (
        UniqueConstraint("product_id", "record_date", name="unique_product_date"),
        CheckConstraint("quantity_sold >= 0", name="quantity_sold_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    product_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("products.id", ondelete="CASCADE"))

    record_date: Mapped[Date] = mapped_column(Date, nullable=False)
    quantity_sold: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_price: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False)

    is_promotion: Mapped[bool] = mapped_column(Boolean, default=False)
    discount_percentage: Mapped[float] = mapped_column(Numeric(5, 2), default=0.00)
    is_holiday: Mapped[bool] = mapped_column(Boolean, default=False)
    weather_condition: Mapped[str | None] = mapped_column(String(50))
    temperature_celsius: Mapped[float | None] = mapped_column(Numeric(4, 1))

    revenue: Mapped[float] = mapped_column(
        Numeric(12, 2),
        Computed("quantity_sold * unit_price * (1 - discount_percentage / 100)", persisted=True),
    )

    product: Mapped["Product"] = relationship(back_populates="sales_records")
