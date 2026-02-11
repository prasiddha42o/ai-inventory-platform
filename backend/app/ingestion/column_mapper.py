"""Fuzzy column-name auto-mapping for arbitrary CSV headers -> canonical schema fields.

Per FR-DATA-01: if the best-guess mapping for a required field scores below
CONFIDENCE_THRESHOLD, ingestion should fall back to asking the user to map that
column manually rather than guessing silently.
"""
from __future__ import annotations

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


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def auto_map_columns(csv_headers: list[str]) -> list[ColumnMapping]:
    """Best-effort mapping of each canonical field to one of the given CSV headers."""
    mappings: list[ColumnMapping] = []

    for field, aliases in CANONICAL_FIELDS.items():
        best_header: str | None = None
        best_score = 0.0

        for header in csv_headers:
            score = max(_similarity(header, alias) for alias in aliases)
            if score > best_score:
                best_score = score
                best_header = header

        needs_review = best_score < CONFIDENCE_THRESHOLD
        mappings.append(
            ColumnMapping(
                canonical_field=field,
                source_column=best_header if best_score > 0 else None,
                confidence=round(best_score, 3),
                needs_manual_review=needs_review,
            )
        )

    return mappings


def unresolved_required_fields(mappings: list[ColumnMapping]) -> list[str]:
    """Required fields that still need a human-supplied column mapping."""
    by_field = {m.canonical_field: m for m in mappings}
    return [
        field
        for field in REQUIRED_FIELDS
        if by_field[field].needs_manual_review or by_field[field].source_column is None
    ]
