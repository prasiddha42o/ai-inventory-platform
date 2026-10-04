import uuid
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from app.api.routes.ingestion import _to_record
from app.ingestion import upload_cache
from app.ingestion.cleaning import parse_dates, parse_flags, parse_numbers, prepare_upload
from app.ingestion.column_mapper import auto_map_columns, resolve_mapping

SAMPLES = Path(__file__).resolve().parents[3] / "test"
TODAY = date(2026, 12, 1)
CORE = {"record_date": "record_date", "quantity_sold": "quantity_sold", "unit_price": "unit_price"}


def upload(rows: list[dict], **extra_mapping):
    return prepare_upload(pd.DataFrame(rows, dtype=str).fillna(""), {**CORE, **extra_mapping}, today=TODAY)


def row(day="2026-01-01", qty="5", price="2.50", **extra):
    return {"record_date": day, "quantity_sold": qty, "unit_price": price, **extra}


class TestColumnMapping:
    def test_friendly_headers_need_no_manual_help(self):
        headers = ["Date", "Units Sold", "Price", "Promo", "Discount", "Holiday", "Weather", "Temp"]
        mapping = resolve_mapping(headers, {})
        assert mapping["record_date"] == "Date"
        assert mapping["quantity_sold"] == "Units Sold"
        assert mapping["temperature_celsius"] == "Temp"
        assert len(mapping) == 8

    def test_a_header_feeds_only_one_field(self):
        used = [m.source_column for m in auto_map_columns(["date", "price", "promo"]) if m.source_column]
        assert len(used) == len(set(used))

    def test_manual_choice_overrides_automatic(self):
        mapping = resolve_mapping(["date", "qty", "price", "list"], {"unit_price": "list"})
        assert mapping["unit_price"] == "list"

    @pytest.mark.parametrize(
        "manual,message",
        [
            ({}, "quantity_sold"),
            ({"quantity_sold": "nope"}, "no column"),
            ({"bogus": "Units"}, "Unknown field"),
            ({"quantity_sold": "X", "is_holiday": "X"}, "only be mapped to one"),
        ],
    )
    def test_invalid_mappings_are_refused(self, manual, message):
        with pytest.raises(ValueError, match=message):
            resolve_mapping(["date", "price", "X"], manual)


class TestParsing:
    def test_day_first_dates_are_read_consistently(self):
        parsed = parse_dates(pd.Series(["03/04/2026", "13/04/2026"]))
        assert list(parsed) == [pd.Timestamp("2026-04-03"), pd.Timestamp("2026-04-13")]

    def test_one_bad_date_does_not_spoil_the_rest(self):
        assert parse_dates(pd.Series(["garbage", "2026-01-02"])).isna().tolist() == [True, False]

    def test_timestamps_with_time_and_compact_dates(self):
        assert parse_dates(pd.Series(["2026-01-02 13:45:00"]))[0] == pd.Timestamp("2026-01-02")
        assert parse_dates(pd.Series(["20260102"]))[0] == pd.Timestamp("2026-01-02")

    def test_flags_read_words_not_truthiness(self):
        values, unknown = parse_flags(pd.Series(["no", "False", "0", "", "yes", "TRUE", "1", "maybe"]))
        assert values.tolist() == [False] * 4 + [True] * 3 + [False]
        assert unknown == 1

    def test_numbers_tolerate_formatting(self):
        assert parse_numbers(pd.Series(["$1,234.50", "15%", " 7 "])).tolist() == [1234.5, 15.0, 7.0]


class TestPrepareUpload:
    def test_bad_rows_are_rejected_with_reasons(self):
        result = upload(
            [row(), row("garbage"), row("2026-01-03", "-5"), row("2026-01-04", "abc"),
             row("2026-01-05", "5", "-1"), row("2027-06-01"), row("1990-01-01")]
        )
        assert len(result.rows) == 1
        assert result.rejected_count == 6
        assert any("date" in r for r in result.rejected_reasons)
        assert any("future" in r for r in result.rejected_reasons)

    def test_missing_days_are_not_invented(self):
        result = upload([row("2026-01-01"), row("2026-01-04")])
        assert len(result.rows) == 2

    def test_same_date_in_different_spellings_is_a_duplicate(self):
        result = upload([row("2026-01-01", "5"), row("2026-01-01 00:00:00", "9")])
        assert result.duplicates_removed == 1
        assert result.rows["quantity_sold"].tolist() == [5]

    def test_blank_quantity_is_filled_by_date_order_and_reported(self):
        result = upload([row("2026-01-03", ""), row("2026-01-01", "4"), row("2026-01-02", "8")])
        assert result.rows["quantity_sold"].tolist() == [4, 8, 8]
        assert "1 blank quantity_sold" in result.warnings[0]

    def test_promotion_spikes_are_kept(self):
        rows = [row(f"2026-01-{d:02d}", str(20 + d % 3)) for d in range(1, 21)] + [row("2026-01-21", "90")]
        result = upload(rows)
        assert result.outliers_flagged == 1
        assert 90 in result.rows["quantity_sold"].tolist()

    def test_bad_optional_values_do_not_cost_the_row(self):
        result = upload(
            [row(disc="250", temp="hot", wx="")],
            discount_percentage="disc", temperature_celsius="temp", weather_condition="wx",
        )
        record = _to_record(uuid.uuid4(), result.rows.to_dict(orient="records")[0])
        assert record.discount_percentage == 0.0
        assert record.temperature_celsius is None
        assert record.weather_condition is None
        assert record.is_promotion is False
        assert len(result.warnings) == 2

    def test_all_blank_quantity_yields_no_rows(self):
        result = upload([row(qty=""), row("2026-01-02", "")])
        assert len(result.rows) == 0
        assert result.rejected_count == 2

    def test_nothing_left_after_rejection(self):
        assert len(upload([row("garbage")]).rows) == 0


@pytest.mark.parametrize(
    "name,manual,inserted",
    [
        ("clean", {}, 120),
        ("friendly", {}, 120),
        # planted: one duplicate date, one negative quantity, one blank quantity
        ("messy", {"record_date": "TxnDate", "quantity_sold": "UnitsMoved", "unit_price": "PricePerUnit"}, 91),
    ],
)
def test_sample_files(name, manual, inserted):
    df = pd.read_csv(SAMPLES / f"{name}_headers.csv", dtype=str, keep_default_na=False)
    result = prepare_upload(df, resolve_mapping(list(df.columns), manual), today=TODAY)
    assert len(result.rows) == inserted
    assert len(result.rows) + result.rejected_count + result.duplicates_removed == len(df)


class TestUploadCache:
    def test_token_only_works_for_its_owner(self):
        owner, df = uuid.uuid4(), pd.DataFrame({"a": [1]})
        token = upload_cache.put(owner, df)
        assert upload_cache.get(uuid.uuid4(), token) is None
        assert upload_cache.get(owner, token) is df

    def test_old_uploads_are_evicted(self):
        owner = uuid.uuid4()
        tokens = [upload_cache.put(owner, pd.DataFrame()) for _ in range(4)]
        assert upload_cache.get(owner, tokens[0]) is None
        assert upload_cache.get(owner, tokens[-1]) is not None

    def test_expired_token(self, monkeypatch):
        owner = uuid.uuid4()
        token = upload_cache.put(owner, pd.DataFrame())
        now = upload_cache.time.time()
        monkeypatch.setattr(upload_cache.time, "time", lambda: now + 16 * 60)
        assert upload_cache.get(owner, token) is None
