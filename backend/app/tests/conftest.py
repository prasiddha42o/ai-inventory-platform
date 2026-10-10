"""Points the app at a throwaway database before any of it is imported.

backend/.env usually holds a real database's URL. Tests must never reach it,
so DATABASE_URL is always overridden here: with TEST_DATABASE_URL if set (the
integration tests need one), otherwise with an address nothing listens on.
"""
import os

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

os.environ["DATABASE_URL"] = TEST_DATABASE_URL or "postgresql+psycopg2://none:none@127.0.0.1:1/none"
os.environ["ENVIRONMENT"] = "test"
os.environ["SECRET_KEY"] = "test-secret-key-0123456789abcdef0123456789"
os.environ["MLFLOW_TRACKING_URI"] = "http://127.0.0.1:9"  # nothing there: tracking is best-effort
