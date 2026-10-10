import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.ml.models.registry import MODEL_REGISTRY


class TrainingJobCreate(BaseModel):
    selected_models: list[str] = Field(min_length=1)
    horizon: int = Field(default=7, ge=1, le=90)
    min_train_size: int = Field(default=30, ge=14, le=730)

    @field_validator("selected_models")
    @classmethod
    def _known_models(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(MODEL_REGISTRY))
        if unknown:
            raise ValueError(f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(sorted(MODEL_REGISTRY))}")
        return list(dict.fromkeys(value))


class TrainingJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: str
    selected_models: list[str]
    best_model_name: str | None
    metrics_summary: dict | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class TrainingJobProgress(BaseModel):
    job_id: uuid.UUID
    status: str
    best_model_name: str | None = None
    error_message: str | None = None
