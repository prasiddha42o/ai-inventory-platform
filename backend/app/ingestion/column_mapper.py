"""Fuzzy column-name auto-mapping for arbitrary CSV headers -> canonical schema fields.

Per FR-DATA-01: if the best-guess mapping for a required field scores below
CONFIDENCE_THRESHOLD, ingestion should fall back to asking the user to map that
column manually rather than guessing silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

CONFIDENCE_THRESHOLD = 0.85

# canonical field -> plausible header aliases we expect to see in the wild
CANONICAL_FIELDS: dict[str, list[str]] = {
    "record_date": ["date", "record_date", "sale_date", "day", "transaction_date"],
    "quantity_sold": ["quantity_sold", "qty", "quantity", "units_sold", "sales_qty"],
    "unit_price": ["unit_price", "price", "sale_price", "selling_price"],
    "is_promotion": ["is_promotion", "promo", "promotion", "on_promo", "promo_active"],
    "discount_percentage": ["discount_percentage", "discount", "discount_pct", "promo_discount"],
    "is_holiday": ["is_holiday", "holiday", "holiday_flag"],
    "weather_condition": ["weather_condition", "weather", "weather_code"],
    "temperature_celsius": ["temperature_celsius", "temp", "temperature", "temp_c"],
}

REQUIRED_FIELDS = {"record_date", "quantity_sold", "unit_price"}


@dataclass
class ColumnMapping:
    canonical_field: str
    source_column: str | None
    confidence: float
    needs_manual_review: bool


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalise(a), _normalise(b)).ratio()


def auto_map_columns(csv_headers: list[str]) -> list[ColumnMapping]:
    """Best-effort mapping of each canonical field to one of the given CSV headers.

    Strongest matches are assigned first and each header is used at most once,
    so one column can't silently feed two fields.
    """
    scored = sorted(
        (
            (max(_similarity(header, alias) for alias in aliases), field, header)
            for field, aliases in CANONICAL_FIELDS.items()
            for header in csv_headers
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    assigned: dict[str, tuple[str, float]] = {}
    used: set[str] = set()
    for score, field, header in scored:
        if score > 0 and field not in assigned and header not in used:
            assigned[field] = (header, score)
            used.add(header)

    mappings = []
    for field in CANONICAL_FIELDS:
        header, score = assigned.get(field, (None, 0.0))
        mappings.append(
            ColumnMapping(
                canonical_field=field,
                source_column=header,
                confidence=round(score, 3),
                needs_manual_review=score < CONFIDENCE_THRESHOLD,
            )
        )
    return mappings


def resolve_mapping(csv_headers: list[str], manual: dict[str, str]) -> dict[str, str]:
    """Canonical field -> CSV column: confident automatic matches, overridden by
    `manual`. Raises ValueError if a choice is invalid or a required field is missing.
    """
    for field, header in manual.items():
        if field not in CANONICAL_FIELDS:
            raise ValueError(f"Unknown field '{field}'")
        if header not in csv_headers:
            raise ValueError(f"The file has no column '{header}'")
    if len(set(manual.values())) != len(manual):
        raise ValueError("A column can only be mapped to one field")

    mapping = {
        m.canonical_field: m.source_column
        for m in auto_map_columns(csv_headers)
        if not m.needs_manual_review and m.source_column not in manual.values()
    }
    mapping.update(manual)

    missing = sorted(REQUIRED_FIELDS - mapping.keys())
    if missing:
        raise ValueError(f"Map required field(s) first: {', '.join(missing)}")
    return mapping


def unresolved_required_fields(mappings: list[ColumnMapping]) -> list[str]:
    """Required fields that still need a human-supplied column mapping."""
    by_field = {m.canonical_field: m for m in mappings}
    return [
        field
        for field in REQUIRED_FIELDS
        if by_field[field].needs_manual_review or by_field[field].source_column is None
    ]
