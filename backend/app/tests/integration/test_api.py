import io
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import app

from .conftest import V1, Client, sales_csv


class TestAuth:
    def test_requires_a_token(self, alice):
        assert TestClient(app).get(f"{V1}/products").status_code in (401, 403)
        assert TestClient(app).get(f"{V1}/auth/me", headers={"Authorization": "Bearer x"}).status_code == 401

    def test_email_is_case_insensitive(self, alice):
        http = TestClient(app)
        body = {"email": "ALICE@example.com", "password": "password1"}
        assert http.post(f"{V1}/auth/register", json=body).status_code == 400
        login = http.post(f"{V1}/auth/login", data={"username": "Alice@Example.com", "password": "password1"})
        assert login.status_code == 200

    def test_concurrent_registration_creates_one_account(self, alice):
        body = {"email": "race@example.com", "password": "password1"}
        with ThreadPoolExecutor(5) as pool:
            codes = list(pool.map(lambda _: TestClient(app).post(f"{V1}/auth/register", json=body).status_code, range(5)))
        assert sorted(codes) == [201, 400, 400, 400, 400]

    def test_repeated_failures_are_throttled(self, alice, bob):
        bad = {"username": "bob@example.com", "password": "wrong"}
        codes = [alice.http.post(f"{V1}/auth/login", data=bad).status_code for _ in range(11)]
        assert codes == [401] * 10 + [429]
        ok = alice.http.post(f"{V1}/auth/login", data={"username": "alice@example.com", "password": "password1"})
        assert ok.status_code == 200


class TestProductsAndSales:
    def test_crud(self, alice):
        pid = alice.product()
        alice.call("PATCH", f"/products/{pid}", json={"current_stock": 7, "category": "Dairy"})
        assert alice.call("GET", f"/products/{pid}")["current_stock"] == 7
        alice.call("DELETE", f"/products/{pid}", 204)
        alice.call("GET", f"/products/{pid}", 404)

    def test_sku_is_unique_per_workspace(self, alice, bob):
        alice.product("SAME")
        bob.product("SAME")
        body = {"sku": "SAME", "name": "n", "purchase_price": 1, "selling_price": 2}
        alice.call("POST", "/products", 400, json=body)

    def test_one_sale_per_day(self, alice):
        sale = {"product_id": alice.product(), "record_date": "2026-01-01", "quantity_sold": 4, "unit_price": "2.50",
                "discount_percentage": 10}
        created = alice.call("POST", "/sales", 201, json=sale)
        assert float(created["revenue"]) == 9.0  # computed by the database
        alice.call("POST", "/sales", 400, json=sale)
        alice.call("DELETE", f"/sales/{created['id']}", 204)

    def test_deleting_a_product_removes_its_data(self, alice):
        pid = alice.product()
        alice.upload(pid, sales_csv())
        alice.train("linear_regression")
        alice.call("POST", f"/inventory/recommendations/{pid}/generate", 201, json={})
        alice.call("DELETE", f"/products/{pid}", 204)
        assert alice.call("GET", "/inventory/recommendations") == []


class TestIngestion:
    def test_upload_then_reupload(self, alice):
        pid = alice.product()
        assert alice.upload(pid, sales_csv(60))["rows_inserted"] == 60
        again = alice.upload(pid, sales_csv(60))
        assert (again["rows_inserted"], again["rows_already_present"]) == (0, 60)
        sales = alice.call("GET", f"/sales/{pid}")
        assert sales[0]["is_promotion"] is True and sales[1]["is_promotion"] is False

    def test_token_belongs_to_the_uploader(self, alice, bob):
        preview = alice.call("POST", "/ingestion/preview", files={"file": ("s.csv", sales_csv().encode())})
        body = {"product_id": bob.product(), "upload_token": preview["upload_token"]}
        bob.call("POST", "/ingestion/commit", 400, json=body)

    def test_a_bad_mapping_can_be_corrected_without_reuploading(self, alice):
        csv = f"when,moved,cost\n{date.today() - timedelta(days=1)},5,2"
        preview = alice.call("POST", "/ingestion/preview", files={"file": ("s.csv", csv.encode())})
        body = {"product_id": alice.product(), "upload_token": preview["upload_token"]}
        alice.call("POST", "/ingestion/commit", 400, json=body)
        body["manual_mappings"] = [
            {"canonical_field": f, "source_column": c}
            for f, c in (("record_date", "when"), ("quantity_sold", "moved"), ("unit_price", "cost"))
        ]
        assert alice.call("POST", "/ingestion/commit", json=body)["rows_inserted"] == 1

    @pytest.mark.parametrize(
        "name,content,code", [("a.txt", b"x", 400), ("a.csv", b"", 400), ("a.csv", b"a,b\n", 400), ("a.csv", b"a" * (10 * 1024 * 1024 + 1), 413)]
    )
    def test_unusable_files(self, alice, name, content, code):
        alice.call("POST", "/ingestion/preview", code, files={"file": (name, content)})


class TestForecastingJourney:
    def test_from_csv_to_recommendation(self, alice):
        pid, empty = alice.product(), alice.product("EMPTY")
        alice.upload(pid, sales_csv())
        job = alice.train("linear_regression", "random_forest")
        assert job["status"] == "COMPLETED", job["error_message"]
        assert "EMPTY: needs at least 51 days" in job["error_message"]
        assert len(job["metrics_summary"][pid]["leaderboard"]) == 4  # plus two baselines

        forecast = alice.call("GET", f"/training/forecasts/{pid}")
        assert [f["forecast_date"] for f in forecast] == [str(date.today() + timedelta(days=i)) for i in range(7)]
        for day in forecast:
            assert day["confidence_lower"] <= day["predicted_quantity"] <= day["confidence_upper"]

        recommendation = alice.call("POST", f"/inventory/recommendations/{pid}/generate", 201, json={})
        assert recommendation["demand_std_source"] == "model_residual"
        alice.call("POST", f"/inventory/recommendations/{pid}/generate", 201, json={})
        assert len(alice.call("GET", "/inventory/recommendations")) == 1  # current one only
        alice.call("POST", f"/inventory/recommendations/{empty}/generate", 400, json={})

    def test_explanation_describes_the_current_forecast(self, alice, monkeypatch):
        # the winner depends on the data; force one that can be explained
        from app.workers import training_task

        monkeypatch.setattr(
            training_task, "pick_best_model", lambda results: next(r for r in results if r.model_name == "xgboost")
        )
        pid = alice.product()
        alice.upload(pid, sales_csv())
        alice.train("xgboost")
        total = sum(f["predicted_quantity"] for f in alice.call("GET", f"/training/forecasts/{pid}"))
        explanation = alice.call("GET", f"/explanations/{pid}")
        assert explanation["predicted_total"] == pytest.approx(total, abs=0.1)
        assert explanation["horizon_days"] == 7
        parts = explanation["baseline"] + sum(c["contribution"] for c in explanation["contributions"])
        assert parts == pytest.approx(explanation["predicted_total"], abs=0.2)

    def test_exports_hold_only_the_latest_forecast(self, alice):
        pid = alice.product("牛乳")
        alice.upload(pid, sales_csv())
        alice.call("GET", f"/export/{pid}/pdf", 400)
        alice.train("linear_regression")
        alice.train("linear_regression")
        alice.call("POST", f"/inventory/recommendations/{pid}/generate", 201, json={})
        assert len(alice.call("GET", f"/export/{pid}/csv").text.strip().splitlines()) == 1 + 7
        assert alice.call("GET", f"/export/{pid}/pdf").content.startswith(b"%PDF")
        from openpyxl import load_workbook

        book = load_workbook(io.BytesIO(alice.call("GET", f"/export/{pid}/excel").content))
        assert book.sheetnames == ["Forecast", "Recommendation"]

    def test_predict_and_simulate(self, alice):
        pid = alice.product()
        alice.call("POST", f"/simulation/{pid}", 400, json={})
        alice.upload(pid, sales_csv())
        body = {"forecast_date": str(date.today() + timedelta(days=6)), "promo_active": True}
        assert alice.call("POST", f"/predictions/{pid}", json=body)["predicted_quantity"] > 0
        alice.call("POST", f"/predictions/{pid}", 400, json={"forecast_date": "2020-01-01"})
        assert alice.call("POST", f"/simulation/{pid}", json={"price_change_pct": 100})["recommended_order_qty"] == 0

    def test_nothing_to_forecast_is_a_failed_job(self, alice):
        job = alice.train("linear_regression")
        assert (job["status"], job["error_message"]) == ("FAILED", "No products to forecast")

    def test_one_active_job_at_a_time(self, alice, bob):
        body = {"selected_models": ["linear_regression"]}
        alice.call("POST", "/training/jobs", 201, json=body)
        alice.call("POST", "/training/jobs", 409, json=body)
        bob.call("POST", "/training/jobs", 201, json=body)

    def test_worker_restart_releases_an_interrupted_job(self, alice, bob):
        from app.db.session import SessionLocal
        from app.models import TrainingJob
        from app.workers.tasks import fail_interrupted_jobs

        body = {"selected_models": ["linear_regression"]}
        running = alice.call("POST", "/training/jobs", 201, json=body)["id"]
        queued = bob.call("POST", "/training/jobs", 201, json=body)["id"]
        with SessionLocal() as db:
            db.get(TrainingJob, running).status = "RUNNING"
            db.commit()
        fail_interrupted_jobs()
        assert alice.call("GET", f"/training/jobs/{running}")["status"] == "FAILED"
        assert bob.call("GET", f"/training/jobs/{queued}")["status"] == "PENDING"  # still in the queue
        alice.call("POST", "/training/jobs", 201, json=body)

    def test_jobs_list_newest_first(self, alice):
        first = alice.train("linear_regression")["id"]
        second = alice.call("POST", "/training/jobs", 201, json={"selected_models": ["xgboost"]})["id"]
        assert [j["id"] for j in alice.call("GET", "/training/jobs")] == [second, first]


class TestWorkspaceIsolation:
    @pytest.mark.parametrize(
        "method,path,body",
        [
            ("GET", "/products/{p}", None), ("PATCH", "/products/{p}", {"name": "x"}), ("DELETE", "/products/{p}", None),
            ("GET", "/sales/{p}", None), ("DELETE", "/sales/{s}", None),
            ("POST", "/sales", {"product_id": "{p}", "record_date": "2026-02-02", "quantity_sold": 1, "unit_price": 1}),
            ("POST", "/ingestion/commit", {"product_id": "{p}", "upload_token": "t"}),
            ("GET", "/training/jobs/{j}", None), ("GET", "/training/forecasts/{p}", None),
            ("GET", "/inventory/recommendations/{p}", None), ("POST", "/inventory/recommendations/{p}/generate", {}),
            ("GET", "/explanations/{p}", None), ("POST", "/simulation/{p}", {}),
            ("POST", "/predictions/{p}", {"forecast_date": "2030-01-01"}),
            ("GET", "/export/{p}/csv", None), ("GET", "/export/{p}/excel", None), ("GET", "/export/{p}/pdf", None),
        ],
    )
    def test_other_users_data_does_not_exist(self, alice, bob, method, path, body):
        p = alice.product()
        sale = {"product_id": p, "record_date": "2026-01-01", "quantity_sold": 1, "unit_price": 1}
        ids = {
            "p": p,
            "s": alice.call("POST", "/sales", 201, json=sale)["id"],
            "j": alice.call("POST", "/training/jobs", 201, json={"selected_models": ["xgboost"]})["id"],
        }
        if body:
            body = {k: v.format(**ids) if isinstance(v, str) else v for k, v in body.items()}
        bob.call(method, path.format(**ids), 404, json=body)
        assert alice.call("GET", f"/products/{p}")["name"] == "SKU-1"

    def test_lists_only_show_your_own(self, alice, bob):
        alice.product()
        alice.call("POST", "/training/jobs", 201, json={"selected_models": ["xgboost"]})
        for path in ("/products", "/training/jobs", "/inventory/recommendations"):
            assert bob.call("GET", path) == []


class TestJobWebSocket:
    @pytest.fixture
    def job_id(self, alice):
        return alice.train("linear_regression")["id"]

    def connect(self, job_id, message):
        with TestClient(app).websocket_connect(f"{V1}/training/jobs/{job_id}/ws") as socket:
            socket.send_text(message)
            return socket.receive_json()

    def test_owner_sees_progress(self, alice, job_id):
        assert self.connect(job_id, f'{{"token": "{alice.token}"}}')["status"] == "FAILED"

    @pytest.mark.parametrize("message", ["{}", "hi", "[]", '{"token": null}', '{"token": "x"}'])
    def test_refuses_without_a_valid_token(self, job_id, message):
        with pytest.raises(WebSocketDisconnect) as exc:
            self.connect(job_id, message)
        assert exc.value.code == 1008

    def test_other_users_job_does_not_exist(self, bob: Client, job_id):
        assert self.connect(job_id, f'{{"token": "{bob.token}"}}') == {"error": "job not found"}


def test_readiness(database):
    assert TestClient(app).get("/health/ready").json() == {"status": "ready"}
