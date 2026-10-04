import uuid

from pydantic import BaseModel


class ColumnMappingOut(BaseModel):
    canonical_field: str
    source_column: str | None
    confidence: float
    needs_manual_review: bool


class CsvPreviewResponse(BaseModel):
    upload_token: str
    headers: list[str]
    sample_rows: list[dict]
    mappings: list[ColumnMappingOut]
    unresolved_required_fields: list[str]


class ManualColumnMap(BaseModel):
    canonical_field: str
    source_column: str


class CsvCommitRequest(BaseModel):
    product_id: uuid.UUID
    upload_token: str
    manual_mappings: list[ManualColumnMap] = []


class CsvCommitResponse(BaseModel):
    rows_received: int
    rows_inserted: int
    rows_rejected: int
    rejected_reasons: list[str]
    rows_already_present: int = 0  # a record already exists for that date; left untouched
    duplicates_removed: int = 0  # same date more than once in the file; first kept
    outliers_flagged: int = 0  # inserted, but worth a look
    warnings: list[str] = []
