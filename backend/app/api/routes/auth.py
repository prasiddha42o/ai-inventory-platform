from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.core.security import create_access_token, hash_password, verify_login
from app.core.throttle import login_throttle
from app.db.session import get_db
from app.models.user import User
from app.schemas.user import Token, UserCreate, UserRead

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _find_user(db: Session, email: str) -> User | None:
    # lower() rather than a plain match: accounts created before addresses were
    # normalised may be stored in mixed case
    return db.scalar(select(User).where(func.lower(User.email) == email.strip().lower()))


@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register(payload: UserCreate, db: Session = Depends(get_db)) -> User:
    taken = HTTPException(status.HTTP_400_BAD_REQUEST, "Email already registered")
    if _find_user(db, payload.email):
        raise taken

    user = User(
        email=payload.email.lower(),
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:  # registered concurrently, after the check above
        db.rollback()
        raise taken from exc
    db.refresh(user)
    return user


@router.post("/login", response_model=Token)
def login(
    request: Request, form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)
) -> Token:
    # keyed by address *and* account, so a stranger can't lock someone else out
    key = f"{request.client.host if request.client else '-'}|{form_data.username.strip().lower()}"
    retry_after = login_throttle.retry_after(key)
    if retry_after is not None:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many failed sign-in attempts -- try again later",
            headers={"Retry-After": str(retry_after)},
        )

    user = _find_user(db, form_data.username)
    if not verify_login(form_data.password, user.hashed_password if user else None):
        login_throttle.record_failure(key)
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    login_throttle.reset(key)
    return Token(access_token=create_access_token(subject=str(user.id)))


@router.get("/me", response_model=UserRead)
def read_current_user(current_user: User = Depends(get_current_user)) -> User:
    return current_user
