"""per-workspace SKUs, job creation time, missing NOT NULLs and indexes

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-02

"""
import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

# (table, column, value for existing nulls). Required by the models all along,
# but never by the database.
REQUIRED_VALUES = [
    ("users", "created_at", "now()"),
    ("products", "min_stock", "10"),
    ("products", "max_stock", "500"),
    ("products", "lead_time_days", "7"),
    ("products", "unit", "'units'"),
    ("products", "created_at", "now()"),
    ("sales_records", "is_promotion", "false"),
    ("sales_records", "discount_percentage", "0"),
    ("sales_records", "is_holiday", "false"),
    ("inventory_recommendations", "generated_at", "now()"),
]
# No value to invent for these. The app always sets them; if a hand-inserted
# row doesn't, the migration stops and rolls back rather than deleting it.
REQUIRED_OWNERS = [
    ("products", "user_id"),
    ("sales_records", "product_id"),
    ("training_jobs", "user_id"),
    ("forecast_results", "job_id"),
    ("forecast_results", "product_id"),
    ("inventory_recommendations", "product_id"),
]


def upgrade() -> None:
    op.drop_constraint("products_sku_key", "products", type_="unique")
    op.create_unique_constraint("unique_user_sku", "products", ["user_id", "sku"])

    # nullable while existing jobs are backfilled with the best time known
    op.add_column("training_jobs", sa.Column("created_at", sa.DateTime(timezone=True)))
    op.execute("UPDATE training_jobs SET created_at = COALESCE(started_at, completed_at, now())")
    op.alter_column("training_jobs", "created_at", nullable=False, server_default=sa.func.now())

    for table, column, value in REQUIRED_VALUES:
        op.execute(f"UPDATE {table} SET {column} = {value} WHERE {column} IS NULL")
        op.alter_column(table, column, nullable=False)
    for table, column in REQUIRED_OWNERS:
        op.alter_column(table, column, nullable=False)

    op.create_index("ix_training_jobs_user_created", "training_jobs", ["user_id", "created_at"])
    op.create_index("ix_forecast_results_product_job", "forecast_results", ["product_id", "job_id"])
    op.create_index("ix_forecast_results_job", "forecast_results", ["job_id"])
    op.create_index("ix_recommendations_product_generated", "inventory_recommendations", ["product_id", "generated_at"])


def downgrade() -> None:
    """Fails if two workspaces share a SKU by now -- rename one of them first."""
    op.drop_index("ix_recommendations_product_generated", "inventory_recommendations")
    op.drop_index("ix_forecast_results_job", "forecast_results")
    op.drop_index("ix_forecast_results_product_job", "forecast_results")
    op.drop_index("ix_training_jobs_user_created", "training_jobs")
    for table, column in [(t, c) for t, c, _ in REQUIRED_VALUES] + REQUIRED_OWNERS:
        op.alter_column(table, column, nullable=True)
    op.drop_column("training_jobs", "created_at")
    op.drop_constraint("unique_user_sku", "products", type_="unique")
    op.create_unique_constraint("products_sku_key", "products", ["sku"])
