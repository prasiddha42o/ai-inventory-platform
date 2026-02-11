import io

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app.core.deps import get_current_user
from app.ingestion.column_mapper import auto_map_columns, unresolved_required_fields
from app.ingestion.upload_cache import put
from app.models.user import User
from app.schemas.ingestion import ColumnMappingOut, CsvPreviewResponse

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
