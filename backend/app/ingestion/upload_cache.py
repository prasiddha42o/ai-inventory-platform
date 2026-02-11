"""Short-lived in-memory holding area for an uploaded CSV between preview and commit.

A CSV upload is a two-step flow: POST /preview parses the file and returns the
auto-detected column mapping for the user to confirm/correct, then POST /commit
actually writes rows. We hold the parsed DataFrame server-side, keyed by an
opaque token, so the client only has to round-trip a small token instead of the
whole file.

An in-memory dict is fine for a single-instance reference deployment; a real
multi-worker deployment would back this with Redis (the platform already runs
one for Celery/broker duties).
"""
from __future__ import annotations

import time
import uuid

import pandas as pd

_TTL_SECONDS = 15 * 60
_store: dict[str, tuple[float, pd.DataFrame]] = {}


def put(df: pd.DataFrame) -> str:
    token = str(uuid.uuid4())
    _store[token] = (time.time() + _TTL_SECONDS, df)
    return token


def get(token: str) -> pd.DataFrame | None:
    entry = _store.get(token)
    if entry is None:
        return None
    expires_at, df = entry
    if time.time() > expires_at:
        _store.pop(token, None)
        return None
    return df


def pop(token: str) -> pd.DataFrame | None:
    df = get(token)
    _store.pop(token, None)
    return df
