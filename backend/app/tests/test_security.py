import uuid
from datetime import date, timedelta

import jwt
import pytest
from pydantic import ValidationError

from app.core import throttle
from app.core.config import Settings, settings
from app.core.security import create_access_token, decode_access_token, hash_password, verify_login
from app.schemas.inventory import GenerateRecommendationRequest
from app.schemas.product import ProductCreate, ProductUpdate
from app.schemas.sales_record import SalesRecordCreate
from app.schemas.user import UserCreate


class TestSecretKey:
    @pytest.mark.parametrize("secret", ["insecure-dev-secret-change-me", "change-me-to-a-random-64-char-string", "short"])
    def test_production_refuses_a_weak_secret(self, secret):
        with pytest.raises(ValidationError, match="SECRET_KEY"):
            Settings(_env_file=None, environment="production", secret_key=secret)

    def test_production_accepts_a_strong_secret(self):
        Settings(_env_file=None, environment="production", secret_key="x7" * 32)

    def test_development_allows_the_default(self):
        Settings(_env_file=None, environment="development", secret_key="short")


class TestTokens:
    def test_round_trip(self):
        user_id = uuid.uuid4()
        assert decode_access_token(create_access_token(str(user_id))) == user_id

    def test_expired(self):
        assert decode_access_token(create_access_token(str(uuid.uuid4()), timedelta(seconds=-1))) is None

    @pytest.mark.parametrize("payload", [{"sub": str(uuid.uuid4())}, {"exp": 9999999999}, {"sub": "nope", "exp": 9999999999}])
    def test_incomplete_or_malformed_claims(self, payload):
        assert decode_access_token(jwt.encode(payload, settings.secret_key, settings.algorithm)) is None

    def test_unsigned_or_wrongly_signed(self):
        claims = {"sub": str(uuid.uuid4()), "exp": 9999999999}
        assert decode_access_token(jwt.encode(claims, None, "none")) is None
        assert decode_access_token(jwt.encode(claims, "another-key-entirely-0123456789abcdef", "HS256")) is None

    @pytest.mark.parametrize("token", ["", "x", None, 5, {}])
    def test_garbage(self, token):
        assert decode_access_token(token) is None


class TestLogin:
    def test_unknown_account_never_verifies(self):
        assert verify_login("no such user", None) is False

    def test_known_account(self):
        hashed = hash_password("correct horse")
        assert verify_login("correct horse", hashed) is True
        assert verify_login("wrong", hashed) is False


class TestThrottle:
    def test_blocks_after_the_limit_and_recovers(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(throttle.time, "monotonic", lambda: now[0])
        limiter = throttle.FailureThrottle(max_failures=2, window_seconds=60)
        limiter.record_failure("a")
        assert limiter.retry_after("a") is None
        limiter.record_failure("a")
        assert limiter.retry_after("a") == 60
        assert limiter.retry_after("b") is None
        now[0] += 61
        assert limiter.retry_after("a") is None

    def test_success_clears(self):
        limiter = throttle.FailureThrottle(1, 60)
        limiter.record_failure("a")
        limiter.reset("a")
        assert limiter.retry_after("a") is None

    def test_memory_is_bounded(self):
        limiter = throttle.FailureThrottle(1, 60, max_keys=3)
        for i in range(10):
            limiter.record_failure(str(i))
        assert len(limiter._failures) == 3


PRODUCT = {"sku": "S", "name": "N", "purchase_price": "1.00", "selling_price": "2.00"}


class TestProductValidation:
    @pytest.mark.parametrize(
        "field,value",
        [("sku", "  "), ("name", ""), ("purchase_price", -1), ("selling_price", "123456789.00"), ("selling_price", "NaN"),
         ("current_stock", -1), ("max_stock", 10**12), ("lead_time_days", -1), ("category", "x" * 101)],
    )
    def test_create_rejects(self, field, value):
        with pytest.raises(ValidationError):
            ProductCreate(**{**PRODUCT, field: value})

    def test_update_may_clear_optional_fields_only(self):
        assert ProductUpdate(category=None).model_dump(exclude_unset=True) == {"category": None}
        with pytest.raises(ValidationError, match="current_stock"):
            ProductUpdate(current_stock=None)
        with pytest.raises(ValidationError):
            ProductUpdate(lead_time_days=-3)


class TestValidationErrors:
    def test_response_never_echoes_the_input(self):
        from fastapi.testclient import TestClient

        from app.main import app

        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/auth/register", json={"email": "bad", "password": "hunter2"})
        assert response.status_code == 422
        assert "hunter2" not in response.text
        nan = client.post("/api/v1/auth/register", content='{"email": NaN, "password": NaN}')
        assert nan.status_code == 422


class TestOtherValidation:
    @pytest.mark.parametrize(
        "field,value",
        [("quantity_sold", -1), ("unit_price", -1), ("discount_percentage", 101), ("temperature_celsius", 500),
         ("record_date", date.today() + timedelta(days=3)), ("record_date", date(1900, 1, 1)),
         ("quantity_sold", 10**9)],
    )
    def test_sales_record_rejects(self, field, value):
        record = {"product_id": uuid.uuid4(), "record_date": date(2026, 1, 1), "quantity_sold": 1, "unit_price": "100.00"}
        SalesRecordCreate(**record)
        with pytest.raises(ValidationError):
            SalesRecordCreate(**{**record, field: value})

    @pytest.mark.parametrize("field,value", [("service_level", 1), ("service_level", 0), ("on_order", -1), ("review_period_days", -1)])
    def test_recommendation_request_rejects(self, field, value):
        with pytest.raises(ValidationError):
            GenerateRecommendationRequest(**{field: value})

    def test_user_limits(self):
        with pytest.raises(ValidationError):
            UserCreate(email="a@example.com", password="x" * 129)
        with pytest.raises(ValidationError):
            UserCreate(email="a@example.com", password="password1", full_name="x" * 101)
