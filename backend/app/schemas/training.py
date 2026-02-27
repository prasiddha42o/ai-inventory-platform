import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TrainingJobCreate(BaseModel):
    selected_models: list[str] = Field(min_length=1)
    horizon: int = 7
    min_train_size: int = 30


class TrainingJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: str
    selected_models: list[str]
    best_model_name: str | None
    metrics_summary: dict | None
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None


class TrainingJobProgress(BaseModel):
    job_id: uuid.UUID
    status: str
    best_model_name: str | None = None
    error_message: str | None = None
