"""Central application settings, loaded from environment variables / .env."""
from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_SECRET_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AI Inventory Intelligence Platform"
    environment: str = "development"
    debug: bool = True

    # Auth
    secret_key: str = "insecure-dev-secret-change-me"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # Database
    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/inventory_ai"
    async_database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/inventory_ai"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # MLflow (5001: the host port docker-compose publishes)
    mlflow_tracking_uri: str = "http://localhost:5001"

    # CORS
    cors_origins: str = "http://localhost:3000"

    @model_validator(mode="after")
    def _require_real_secret(self) -> "Settings":
        """Anyone who knows the signing key can log in as anyone, so outside
        development the app refuses to start on a placeholder or a short one."""
        if self.environment not in ("development", "test"):
            if "change-me" in self.secret_key or len(self.secret_key) < MIN_SECRET_LENGTH:
                raise ValueError(
                    f"SECRET_KEY must be a random value of at least {MIN_SECRET_LENGTH} characters "
                    f"when ENVIRONMENT={self.environment}"
                )
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
