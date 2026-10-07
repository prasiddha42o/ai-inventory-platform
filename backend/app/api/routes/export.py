import re
import uuid
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.queries import get_owned_product, latest_forecast
from app.core.deps import get_current_user
from app.db.session import get_db
from app.export.report_export import (
    ForecastRow,
    RecommendationSummary,
    export_forecast_csv,
    export_forecast_excel,
    export_summary_pdf,
)
from app.models.inventory_recommendation import InventoryRecommendation
from app.models.product import Product
from app.models.user import User

router = APIRouter(prefix="/api/v1/export", tags=["export"])


def _attachment(product: Product, suffix: str) -> dict[str, str]:
    """SKUs are free text, but headers are latin-1 and a quote would end the
    filename early: an ASCII-safe name, plus the real one for browsers that take it."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", product.sku).strip("_") or "product"
    full = quote(f"{product.sku}_{suffix}", safe="")
    return {"Content-Disposition": f"attachment; filename=\"{safe}_{suffix}\"; filename*=UTF-8''{full}"}


def _get_export_data(db: Session, product_id: uuid.UUID, user: User) -> tuple[Product, list[ForecastRow], RecommendationSummary | None]:
    product = get_owned_product(db, product_id, user)

    forecast_rows = [
        ForecastRow(
            forecast_date=r.forecast_date,
            predicted_quantity=float(r.predicted_quantity),
            model_used=r.model_used,
            confidence_lower=float(r.confidence_lower) if r.confidence_lower is not None else None,
            confidence_upper=float(r.confidence_upper) if r.confidence_upper is not None else None,
        )
        for r in latest_forecast(db, product.id)
    ]

    latest_rec = db.scalar(
        select(InventoryRecommendation)
        .where(InventoryRecommendation.product_id == product.id)
        .order_by(InventoryRecommendation.generated_at.desc())
        .limit(1)
    )
    recommendation = (
        RecommendationSummary(
            product_name=product.name,
            sku=product.sku,
            current_stock=latest_rec.current_stock,
            safety_stock=latest_rec.safety_stock,
            reorder_point=latest_rec.reorder_point,
            recommended_purchase_qty=latest_rec.recommended_purchase_qty,
            urgency_status=latest_rec.urgency_status,
        )
        if latest_rec
        else None
    )

    return product, forecast_rows, recommendation


@router.get("/{product_id}/csv")
def export_csv(
    product_id: uuid.UUID, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)
) -> Response:
    product, rows, _ = _get_export_data(db, product_id, current_user)
    content = export_forecast_csv(rows)
    return Response(
        content=content,
        media_type="text/csv",
        headers=_attachment(product, "forecast.csv"),
    )


@router.get("/{product_id}/excel")
def export_excel(
    product_id: uuid.UUID, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)
) -> Response:
    product, rows, recommendation = _get_export_data(db, product_id, current_user)
    content = export_forecast_excel(rows, recommendation)
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=_attachment(product, "report.xlsx"),
    )


@router.get("/{product_id}/pdf")
def export_pdf(
    product_id: uuid.UUID, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)
) -> Response:
    product, rows, recommendation = _get_export_data(db, product_id, current_user)
    if recommendation is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No recommendation generated yet -- nothing to summarize")

    content = export_summary_pdf(recommendation, rows)
    return Response(
        content=content,
        media_type="application/pdf",
        headers=_attachment(product, "summary.pdf"),
    )
