import uuid

from sqlalchemy import Date, ForeignKey, Numeric, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class ForecastResult(Base):
    """A single (product, date) demand prediction produced by the winning model of a job."""

    __tablename__ = "forecast_results"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("training_jobs.id", ondelete="CASCADE"))
    product_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("products.id", ondelete="CASCADE"))

    forecast_date: Mapped[Date] = mapped_column(Date, nullable=False)
    predicted_quantity: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False)
    confidence_lower: Mapped[float | None] = mapped_column(Numeric(10, 2))
    confidence_upper: Mapped[float | None] = mapped_column(Numeric(10, 2))
    model_used: Mapped[str] = mapped_column(String(64), nullable=False)

    job: Mapped["TrainingJob"] = relationship(back_populates="forecast_results")
