"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-02-04

"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # gen_random_uuid() is built in since Postgres 13, so no pgcrypto extension
    # (which needs elevated rights to create) is required
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("email", sa.String(255), unique=True, nullable=False),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("full_name", sa.String(100)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "products",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE")),
        sa.Column("sku", sa.String(64), unique=True, nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("category", sa.String(100)),
        sa.Column("brand", sa.String(100)),
        sa.Column("supplier", sa.String(100)),
        sa.Column("purchase_price", sa.Numeric(10, 2), nullable=False),
        sa.Column("selling_price", sa.Numeric(10, 2), nullable=False),
        sa.Column("current_stock", sa.Integer, nullable=False, server_default="0"),
        sa.Column("min_stock", sa.Integer, server_default="10"),
        sa.Column("max_stock", sa.Integer, server_default="500"),
        sa.Column("lead_time_days", sa.Integer, server_default="7"),
        sa.Column("unit", sa.String(32), server_default="units"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "sales_records",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("product_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("products.id", ondelete="CASCADE")),
        sa.Column("record_date", sa.Date, nullable=False),
        sa.Column("quantity_sold", sa.Integer, nullable=False),
        sa.Column("unit_price", sa.Numeric(10, 2), nullable=False),
        sa.Column("is_promotion", sa.Boolean, server_default=sa.false()),
        sa.Column("discount_percentage", sa.Numeric(5, 2), server_default="0.00"),
        sa.Column("is_holiday", sa.Boolean, server_default=sa.false()),
        sa.Column("weather_condition", sa.String(50)),
        sa.Column("temperature_celsius", sa.Numeric(4, 1)),
        sa.Column(
            "revenue",
            sa.Numeric(12, 2),
            sa.Computed("quantity_sold * unit_price * (1 - discount_percentage / 100)", persisted=True),
        ),
        sa.CheckConstraint("quantity_sold >= 0", name="quantity_sold_non_negative"),
        sa.UniqueConstraint("product_id", "record_date", name="unique_product_date"),
    )

    op.create_table(
        "training_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id", ondelete="CASCADE")),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("selected_models", postgresql.JSONB, nullable=False),
        sa.Column("best_model_name", sa.String(64)),
        sa.Column("metrics_summary", postgresql.JSONB),
        sa.Column("error_message", sa.Text),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
    )

    op.create_table(
        "forecast_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("job_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("training_jobs.id", ondelete="CASCADE")),
        sa.Column("product_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("products.id", ondelete="CASCADE")),
        sa.Column("forecast_date", sa.Date, nullable=False),
        sa.Column("predicted_quantity", sa.Numeric(10, 2), nullable=False),
        sa.Column("confidence_lower", sa.Numeric(10, 2)),
        sa.Column("confidence_upper", sa.Numeric(10, 2)),
        sa.Column("model_used", sa.String(64), nullable=False),
    )

    op.create_table(
        "inventory_recommendations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("product_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("products.id", ondelete="CASCADE")),
        sa.Column("generated_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("forecast_horizon_days", sa.Integer, nullable=False),
        sa.Column("predicted_demand", sa.Integer, nullable=False),
        sa.Column("current_stock", sa.Integer, nullable=False),
        sa.Column("safety_stock", sa.Integer, nullable=False),
        sa.Column("reorder_point", sa.Integer, nullable=False),
        sa.Column("recommended_purchase_qty", sa.Integer, nullable=False),
        sa.Column("urgency_status", sa.String(32), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("inventory_recommendations")
    op.drop_table("forecast_results")
    op.drop_table("training_jobs")
    op.drop_table("sales_records")
    op.drop_table("products")
    op.drop_table("users")
