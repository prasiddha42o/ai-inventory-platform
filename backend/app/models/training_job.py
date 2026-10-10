import uuid

from sqlalchemy import DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class TrainingJobStatus:
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TrainingJob(Base):
    """One async benchmarking run across the selected candidate models for a workspace."""

    __tablename__ = "training_jobs"
    __table_args__ = (Index("ix_training_jobs_user_created", "user_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"))

    status: Mapped[str] = mapped_column(String(32), nullable=False, default=TrainingJobStatus.PENDING)
    selected_models: Mapped[list] = mapped_column(JSONB, nullable=False)
    best_model_name: Mapped[str | None] = mapped_column(String(64))
    metrics_summary: Mapped[dict | None] = mapped_column(JSONB)
    error_message: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[DateTime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[DateTime | None] = mapped_column(DateTime(timezone=True))

    owner: Mapped["User"] = relationship(back_populates="training_jobs")
    forecast_results: Mapped[list["ForecastResult"]] = relationship(back_populates="job", cascade="all, delete-orphan")
