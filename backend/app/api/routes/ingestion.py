import io

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.ingestion.cleaning import clean_sales_dataframe
from app.ingestion.column_mapper import auto_map_columns, unresolved_required_fields
from app.ingestion.upload_cache import pop, put
from app.ingestion.validator import validate_rows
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


@router.post("/preview", response_model=CsvPreviewResponse)
async def preview_csv(
    file: UploadFile,
    current_user: User = Depends(get_current_user),
) -> CsvPreviewResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only .csv files are supported")

    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # pandas raises several distinct parser errors
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "CSV has no rows")

    headers = list(df.columns)
    mappings = auto_map_columns(headers)
    token = put(df)

    return CsvPreviewResponse(
        upload_token=token,
        headers=headers,
        sample_rows=df.head(5).fillna("").to_dict(orient="records"),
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

    df = pop(payload.upload_token)
    if df is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Upload token expired or unknown — re-upload the CSV")

    rename_map = {m.source_column: m.canonical_field for m in payload.manual_mappings}
    df = df.rename(columns=rename_map)

    rows_received = len(df)
    key_columns = [c for c in ["record_date"] if c in df.columns]
    cleaned = clean_sales_dataframe(df, key_columns=key_columns) if key_columns else {"data": df, "report": {}}
    validated = validate_rows(cleaned["data"])

    inserted = 0
    for _, row in validated.valid_rows.iterrows():
        exists = db.scalar(
            select(SalesRecord).where(
                SalesRecord.product_id == product.id,
                SalesRecord.record_date == row["record_date"].date(),
            )
        )
        if exists:
            continue

        db.add(
            SalesRecord(
                product_id=product.id,
                record_date=row["record_date"].date(),
                quantity_sold=int(row.get("quantity_sold", 0)),
                unit_price=float(row.get("unit_price", 0)),
                is_promotion=bool(row.get("is_promotion", False)),
                discount_percentage=float(row.get("discount_percentage", 0) or 0),
                is_holiday=bool(row.get("is_holiday", False)),
                weather_condition=row.get("weather_condition") or None,
                temperature_celsius=row.get("temperature_celsius") or None,
            )
        )
        inserted += 1

    db.commit()

    return CsvCommitResponse(
        rows_received=rows_received,
        rows_inserted=inserted,
        rows_rejected=validated.rejected_count,
        rejected_reasons=validated.rejected_reasons,
    )
