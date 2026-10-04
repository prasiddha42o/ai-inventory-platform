"""Short-lived in-memory holding area for an uploaded CSV between preview and commit.

POST /preview parses the file and returns an opaque token; POST /commit
redeems it. A token only works for the user who uploaded the file.

In-memory is fine for a single API process; running several would need this in
Redis, since preview and commit could land on different ones.
"""
from __future__ import annotations

import threading
import time
import uuid

import pandas as pd

_TTL_SECONDS = 15 * 60
_MAX_PER_USER = 3  # abandoned previews shouldn't pile up in memory
_store: dict[str, tuple[float, uuid.UUID, pd.DataFrame]] = {}
_lock = threading.Lock()


def put(user_id: uuid.UUID, df: pd.DataFrame) -> str:
    token = str(uuid.uuid4())
    now = time.time()
    with _lock:
        for key in [k for k, (expires_at, _, _) in _store.items() if expires_at < now]:
            del _store[key]
        mine = [k for k, (_, owner, _) in _store.items() if owner == user_id]  # oldest first
        for key in mine[: max(0, len(mine) - _MAX_PER_USER + 1)]:
            del _store[key]
        _store[token] = (now + _TTL_SECONDS, user_id, df)
    return token


def get(user_id: uuid.UUID, token: str) -> pd.DataFrame | None:
    with _lock:
        entry = _store.get(token)
    if entry is None or entry[1] != user_id or entry[0] < time.time():
        return None
    return entry[2]


def discard(token: str) -> None:
    with _lock:
        _store.pop(token, None)
