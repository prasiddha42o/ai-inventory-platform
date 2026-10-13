"""Trains a model through a running stack (stdlib only)."""
import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

API = "http://localhost:8000/api/v1"
headers = {}


def call(method, path, body=None, form=None):
    data, kind = None, {}
    if body is not None:
        data, kind = json.dumps(body).encode(), {"Content-Type": "application/json"}
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
    request = urllib.request.Request(API + path, data, {**headers, **kind}, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


user = {"email": f"smoke{int(time.time())}@example.com", "password": "password1"}
call("POST", "/auth/register", user)
token = call("POST", "/auth/login", form={"username": user["email"], "password": user["password"]})
headers["Authorization"] = f"Bearer {token['access_token']}"

product = {"sku": "SMOKE", "name": "Smoke", "purchase_price": 1, "selling_price": 2}
pid = call("POST", "/products", product)["id"]
for i in range(60):
    day = date.today() - timedelta(days=60 - i)
    call("POST", "/sales", {"product_id": pid, "record_date": str(day), "quantity_sold": 20 + i % 7, "unit_price": 2})

job = call("POST", "/training/jobs", {"selected_models": ["xgboost", "prophet", "pytorch_lstm"]})
deadline = time.time() + 600
while job["status"] in ("PENDING", "RUNNING") and time.time() < deadline:
    time.sleep(3)
    job = call("GET", f"/training/jobs/{job['id']}")
assert job["status"] == "COMPLETED", job
ran = {row["model_name"] for row in job["metrics_summary"][pid]["leaderboard"]}
assert {"xgboost", "prophet", "pytorch_lstm"} <= ran, f"some models failed: only {ran} ran"
assert len(call("GET", f"/training/forecasts/{pid}")) == 7
call("POST", f"/inventory/recommendations/{pid}/generate", {})

# tracking is best-effort, so training succeeds even when it's broken
tracking = "http://localhost:5001/api/2.0/mlflow/experiments/get-by-name?experiment_name=inventory-demand-forecasting"
with urllib.request.urlopen(tracking, timeout=30) as response:
    assert json.load(response)["experiment"], "the worker logged nothing to MLflow"

for attempt in range(20):
    try:
        with urllib.request.urlopen("http://localhost:3000/login", timeout=10) as response:
            assert response.status == 200
        break
    except OSError:
        if attempt == 19:
            raise
        time.sleep(2)
print("ok:", job["best_model_name"])
