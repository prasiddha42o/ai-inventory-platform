import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.db.session import get_db
from app.models.product import Product
from app.models.sales_record import SalesRecord
from app.models.user import User
from app.schemas.sales_record import SalesRecordCreate, SalesRecordRead

router = APIRouter(prefix="/api/v1/sales", tags=["sales"])


def _assert_owns_product(db: Session, product_id: uuid.UUID, user: User) -> None:
    product = db.scalar(select(Product).where(Product.id == product_id, Product.user_id == user.id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Product not found")


@router.get("/{product_id}", response_model=list[SalesRecordRead])
def list_sales_records(
    product_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[SalesRecord]:
    _assert_owns_product(db, product_id, current_user)
    stmt = (
        select(SalesRecord)
        .where(SalesRecord.product_id == product_id)
        .order_by(SalesRecord.record_date)
    )
    return list(db.scalars(stmt))


@router.post("", response_model=SalesRecordRead, status_code=status.HTTP_201_CREATED)
def create_sales_record(
    payload: SalesRecordCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SalesRecord:
    _assert_owns_product(db, payload.product_id, current_user)

    existing = db.scalar(
        select(SalesRecord).where(
            SalesRecord.product_id == payload.product_id,
            SalesRecord.record_date == payload.record_date,
        )
    )
    if existing:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "A sales record already exists for this product/date")

    record = SalesRecord(**payload.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.delete("/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_sales_record(
    record_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    record = db.get(SalesRecord, record_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Sales record not found")
    _assert_owns_product(db, record.product_id, current_user)
    db.delete(record)
    db.commit()
