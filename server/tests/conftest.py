"""Shared test setup."""

from collections.abc import Iterator

import psycopg
import pytest

from app import db
from app.config import settings


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """A connection to the TEST database, emptied before each test."""
    connection = db.connect(settings.test_database_url)

    # Safety check: never empty the real database by mistake.
    name = connection.execute("SELECT current_database() AS name").fetchone()["name"]
    assert name.endswith("_test"), f"Tests must use a *_test database, not '{name}'."

    db.init_db(connection)
    connection.execute(
        "TRUNCATE sessions, lines, explanations, words RESTART IDENTITY CASCADE"
    )
    yield connection
    connection.close()
