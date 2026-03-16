"""Password hashing and JWT issuance/verification.

Uses the `bcrypt` library directly rather than passlib's CryptContext.
passlib hasn't been released since 2020 and its bcrypt backend does a
version self-test against internal bcrypt APIs (`bcrypt.__about__`) that
modern bcrypt (>=4.1) removed -- breaks with an AttributeError, and
separately trips over bcrypt 4.x's new hard 72-byte limit during that same
self-test. bcrypt itself is actively maintained and this removes a layer
that was doing nothing for us besides the (mildly buggy) version check.
"""
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.core.config import settings

# bcrypt silently ignores bytes beyond 72 -- passwords are truncated to that
# length here explicitly (rather than left to the library) so hash/verify
# agree on what was actually hashed, and so a very long password doesn't
# raise instead of just being (safely, still >72 bytes of entropy) truncated.
_MAX_PASSWORD_BYTES = 72


def _prepare(password: str) -> bytes:
    return password.encode("utf-8")[:_MAX_PASSWORD_BYTES]


def hash_password(plain_password: str) -> str:
    hashed = bcrypt.hashpw(_prepare(plain_password), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(_prepare(plain_password), hashed_password.encode("utf-8"))
    except ValueError:
        # malformed/foreign hash format -- treat as "doesn't match" rather than raising
        return False


def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload: dict[str, Any] = {"sub": subject, "exp": expire}
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def decode_access_token(token: str) -> str | None:
    """Returns the subject (user id) encoded in the token, or None if invalid/expired."""
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    except JWTError:
        return None
    return payload.get("sub")
