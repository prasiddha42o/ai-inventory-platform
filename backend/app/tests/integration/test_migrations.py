import pytest
from alembic import command
from sqlalchemy import text

from app.db.session import engine


def test_models_and_migrations_agree(database, alembic_config):
    command.check(alembic_config)


@pytest.fixture
def at_0002(database, alembic_config):
    command.downgrade(alembic_config, "0002")
    yield
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM users"))
        connection.execute(text("DELETE FROM products"))
    command.upgrade(alembic_config, "head")


def test_0003_keeps_existing_rows(at_0002, alembic_config):
    with engine.begin() as c:
        user = c.execute(text("INSERT INTO users(email, hashed_password) VALUES ('a@b.c', 'x') RETURNING id")).scalar()
        c.execute(
            text("INSERT INTO products(user_id, sku, name, purchase_price, selling_price, lead_time_days)"
                 " VALUES (:u, 'S', 'n', 1, 2, NULL)"), {"u": user},
        )
        c.execute(
            text("INSERT INTO training_jobs(user_id, status, selected_models, started_at)"
                 " VALUES (:u, 'COMPLETED', '[]', '2026-05-01')"), {"u": user},
        )
    command.upgrade(alembic_config, "head")
    with engine.begin() as c:
        assert c.execute(text("SELECT lead_time_days FROM products")).scalar() == 7
        assert c.execute(text("SELECT created_at = started_at FROM training_jobs")).scalar() is True


def test_0003_stops_at_an_ownerless_row_without_deleting_it(at_0002, alembic_config):
    with engine.begin() as c:
        c.execute(text("INSERT INTO products(sku, name, purchase_price, selling_price) VALUES ('S', 'n', 1, 2)"))
    with pytest.raises(Exception, match="user_id"):
        command.upgrade(alembic_config, "head")
    with engine.begin() as c:
        assert c.execute(text("SELECT count(*) FROM products")).scalar() == 1
        assert c.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0002"
