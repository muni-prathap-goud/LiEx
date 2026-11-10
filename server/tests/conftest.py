"""Shared test setup."""

from collections.abc import Iterator

import psycopg
import pytest

from app import db, speakers
from app.config import settings


@pytest.fixture(autouse=True)
def test_audio_dir(tmp_path):
    """Tests save meeting audio in a temp folder, never in the real data/audio.

    Settings are frozen (no changes by mistake), so we go around that here.
    """
    real = settings.audio_dir, settings.keep_audio, settings.audio_keep_days
    object.__setattr__(settings, "audio_dir", tmp_path / "audio")
    object.__setattr__(settings, "keep_audio", False)  # tests never depend on .env
    object.__setattr__(settings, "audio_keep_days", 0)
    yield settings.audio_dir
    object.__setattr__(settings, "audio_dir", real[0])
    object.__setattr__(settings, "keep_audio", real[1])
    object.__setattr__(settings, "audio_keep_days", real[2])
    speakers._trackers.clear()
    speakers._diarizers.clear()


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
