"""Real Postgres, real migrations, real HTTP routes.

Set TEST_DATABASE_URL to a disposable database whose name ends in _test
(everything in it is dropped). Without it these tests are skipped.
"""
from datetime import date, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.throttle import login_throttle
from app.db.session import Base, engine
from app.main import app
from app.ml import artifacts
from app.tests.conftest import TEST_DATABASE_URL
from app.workers.training_task import run_training_job

BACKEND = Path(__file__).resolve().parents[3]
V1 = "/api/v1"


def pytest_collection_modifyitems(items):
    if not TEST_DATABASE_URL:
        for item in items:
            if "integration" in item.path.parts:
                item.add_marker(pytest.mark.skip(reason="TEST_DATABASE_URL not set"))


@pytest.fixture(scope="session")
def alembic_config() -> Config:
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    return config


@pytest.fixture(scope="session")
def database(alembic_config):
    # everything in it is about to be dropped
    name = engine.url.database or ""
    if not name.endswith("_test"):
        pytest.exit(f"Refusing to wipe database '{name}': TEST_DATABASE_URL must name one ending in _test", 1)
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    command.upgrade(alembic_config, "head")


@pytest.fixture(autouse=True)
def clean(database, monkeypatch, tmp_path):
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {', '.join(Base.metadata.tables)} CASCADE"))
    login_throttle._failures.clear()
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", tmp_path)


class Client:
    """A signed-in user."""

    def __init__(self, email: str):
        self.http = TestClient(app)
        self.http.post(f"{V1}/auth/register", json={"email": email, "password": "password1"})
        response = self.http.post(f"{V1}/auth/login", data={"username": email, "password": "password1"})
        self.token = response.json()["access_token"]
        self.http.headers["Authorization"] = f"Bearer {self.token}"

    def call(self, method: str, path: str, expect: int = 200, **kwargs):
        response = self.http.request(method, V1 + path, **kwargs)
        assert response.status_code == expect, f"{method} {path}: {response.status_code} {response.text}"
        is_json = response.headers.get("content-type") == "application/json"
        return response.json() if is_json and response.content else response

    def product(self, sku="SKU-1", **extra) -> str:
        body = {"sku": sku, "name": sku, "purchase_price": 1, "selling_price": 2, "current_stock": 30, **extra}
        return self.call("POST", "/products", 201, json=body)["id"]

    def upload(self, product_id: str, csv: str, **commit) -> dict:
        preview = self.call("POST", "/ingestion/preview", files={"file": ("sales.csv", csv.encode())})
        body = {"product_id": product_id, "upload_token": preview["upload_token"], **commit}
        return self.call("POST", "/ingestion/commit", json=body)

    def train(self, *models: str) -> dict:
        job = self.call("POST", "/training/jobs", 201, json={"selected_models": list(models)})
        run_training_job.run(job["id"])
        return self.call("GET", f"/training/jobs/{job['id']}")


@pytest.fixture
def alice(monkeypatch) -> Client:
    # no broker here: jobs are run explicitly, in-process, by Client.train
    monkeypatch.setattr(run_training_job, "delay", lambda *args, **kwargs: None)
    return Client("alice@example.com")


@pytest.fixture
def bob(alice) -> Client:
    return Client("bob@example.com")


def sales_csv(days: int = 80) -> str:
    start = date.today() - timedelta(days=days)
    lines = ["Date,Units Sold,Price,Promo"]
    for i in range(days):
        promo = i % 9 == 0
        lines.append(f"{start + timedelta(days=i)},{20 + i % 7 + 15 * promo},2.50,{'yes' if promo else 'no'}")
    return "\n".join(lines)
