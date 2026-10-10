import uuid

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base


class UrgencyStatus:
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    OPTIMAL = "OPTIMAL"
    OVERSTOCKED = "OVERSTOCKED"


class InventoryRecommendation(Base):
    """Snapshot of the safety-stock/ROP/ROQ recommendation for a product at a point in time."""

    __tablename__ = "inventory_recommendations"
    __table_args__ = (Index("ix_recommendations_product_generated", "product_id", "generated_at"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    product_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("products.id", ondelete="CASCADE"))
    generated_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    forecast_horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_demand: Mapped[int] = mapped_column(Integer, nullable=False)
    current_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    safety_stock: Mapped[int] = mapped_column(Integer, nullable=False)
    reorder_point: Mapped[int] = mapped_column(Integer, nullable=False)
    recommended_purchase_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    urgency_status: Mapped[str] = mapped_column(String(32), nullable=False)
    # "model_residual" (sigma_d came from persisted per-fold forecast error)
    # or "historical_fallback" (no residual data yet, fell back to the std
    # of actual historical demand) -- see app.api.routes.inventory.
    demand_std_source: Mapped[str] = mapped_column(String(32), nullable=False, default="historical_fallback")
