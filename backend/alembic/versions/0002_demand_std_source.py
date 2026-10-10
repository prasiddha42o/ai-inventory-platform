"""record which sigma_d source a recommendation used

Revision ID: 0002
Revises: 0001
Create Date: 2026-03-17

Adds `demand_std_source` to inventory_recommendations: "model_residual" when
safety stock's sigma_d came from persisted per-fold forecast residuals
(training_jobs.metrics_summary), "historical_fallback" when no residual data
existed yet and it fell back to the std of actual historical demand. Making
this visible on the row itself -- rather than only in application logs -- is
the point: a silently-chosen fallback is exactly the kind of thing this
column exists to stop being silent.
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "inventory_recommendations",
        sa.Column("demand_std_source", sa.String(32), nullable=False, server_default="historical_fallback"),
    )


def downgrade() -> None:
    op.drop_column("inventory_recommendations", "demand_std_source")
