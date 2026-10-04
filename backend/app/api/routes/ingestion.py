import io
import uuid

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.ingestion import upload_cache
from app.ingestion.cleaning import prepare_upload
from app.ingestion.column_mapper import auto_map_columns, resolve_mapping, unresolved_required_fields
from app.models.product import Product
from app.models.sales_record import SalesRecord
from app.models.user import User
from app.schemas.ingestion import (
    ColumnMappingOut,
    CsvCommitRequest,
    CsvCommitResponse,
    CsvPreviewResponse,
)

router = APIRouter(prefix="/api/v1/ingestion", tags=["ingestion"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_ROWS = 50_000


@router.post("/preview", response_model=CsvPreviewResponse)
async def preview_csv(
    file: UploadFile,
    current_user: User = Depends(get_current_user),
) -> CsvPreviewResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only .csv files are supported")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {MAX_UPLOAD_BYTES // 1024 // 1024} MB"
        )
    try:
        # everything as text: type inference would mangle dates like 20260412
        # before the cleaning stage gets to see what was actually in the file
        df = await run_in_threadpool(
            pd.read_csv, io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig", nrows=MAX_ROWS + 1
        )
    except Exception as exc:  # pandas raises several distinct parser errors
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Could not parse CSV: {exc}") from exc

    if len(df) > MAX_ROWS:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File has more than {MAX_ROWS} rows")
    if df.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "CSV has no rows")

    headers = list(df.columns)
    mappings = auto_map_columns(headers)
    token = upload_cache.put(current_user.id, df)

    return CsvPreviewResponse(
        upload_token=token,
        headers=headers,
        sample_rows=df.head(5).to_dict(orient="records"),
        mappings=[ColumnMappingOut(**vars(m)) for m in mappings],
        unresolved_required_fields=unresolved_required_fields(mappings),
    )


@router.post("/commit", response_model=CsvCommitResponse)
def commit_csv(
    payload: CsvCommitRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CsvCommitResponse:
    product = db.scalar(
        select(Product).where(Product.id == payload.product_id, Product.user_id == current_user.id)
    )
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")

    df = upload_cache.get(current_user.id, payload.upload_token)
    if df is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Upload token expired or unknown — re-upload the CSV")

    try:
        mapping = resolve_mapping(
            list(df.columns), {m.canonical_field: m.source_column for m in payload.manual_mappings}
        )
    except ValueError as exc:
        # the token stays valid, so the mapping can be fixed without re-uploading
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    prepared = prepare_upload(df, mapping)
    existing = set(db.scalars(select(SalesRecord.record_date).where(SalesRecord.product_id == product.id)))
    records = [
        record
        for record in (_to_record(product.id, row) for row in prepared.rows.to_dict(orient="records"))
        if record.record_date not in existing
    ]
    db.add_all(records)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Sales for some of these dates were added meanwhile — commit again"
        ) from exc
    upload_cache.discard(payload.upload_token)

    return CsvCommitResponse(
        rows_received=len(df),
        rows_inserted=len(records),
        rows_rejected=prepared.rejected_count,
        rejected_reasons=prepared.rejected_reasons,
        rows_already_present=len(prepared.rows) - len(records),
        duplicates_removed=prepared.duplicates_removed,
        outliers_flagged=prepared.outliers_flagged,
        warnings=prepared.warnings,
    )


def _to_record(product_id: uuid.UUID, row: dict) -> SalesRecord:
    def number(name: str) -> float | None:
        value = row.get(name)
        return None if value is None or pd.isna(value) else float(value)

    return SalesRecord(
        product_id=product_id,
        record_date=row["record_date"].date(),
        quantity_sold=int(row["quantity_sold"]),
        unit_price=round(float(row["unit_price"]), 2),
        is_promotion=bool(row.get("is_promotion", False)),
        discount_percentage=number("discount_percentage") or 0.0,
        is_holiday=bool(row.get("is_holiday", False)),
        weather_condition=row.get("weather_condition") or None,
        temperature_celsius=number("temperature_celsius"),
    )
