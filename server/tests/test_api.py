"""Tests for the endpoints in app/api.py.

They use the listen_test database and a fake Ollama.
Whisper is real (on the short test recording).
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import api, db, llm
from app.config import settings
from app.main import app

AUDIO = Path(__file__).parent / "audio" / "three_sentences.wav"


@pytest.fixture
def client(conn):
    """A test client that uses the test database. `conn` empties it first."""
    app.dependency_overrides[api.get_db_url] = lambda: settings.test_database_url
    # No "with" here, so the startup code (which uses the real database) does not run.
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def fake_explain(monkeypatch):
    """Replace Ollama. Remember each call."""
    calls = []

    def fake(text, context_lines, client=None):
        calls.append((text, context_lines))
        return f"Meaning: about '{text}'"

    monkeypatch.setattr(llm, "explain", fake)
    return calls


# ---------- /sessions ----------


def test_start_session(client, conn):
    response = client.post("/sessions", json={"title": "Weekly sync"})

    assert response.status_code == 200
    session_id = response.json()["id"]
    row = conn.execute(
        "SELECT title, started_at, ended_at FROM sessions WHERE id = %s", (session_id,)
    ).fetchone()
    assert row["title"] == "Weekly sync"
    assert row["started_at"] is not None
    assert row["ended_at"] is None


def test_start_session_without_title(client):
    response = client.post("/sessions")
    assert response.status_code == 200
    assert isinstance(response.json()["id"], int)


# ---------- /transcribe ----------


def test_transcribe_saves_lines(client, conn):
    with AUDIO.open("rb") as f:
        response = client.post("/transcribe", files={"file": ("meeting.wav", f)})

    assert response.status_code == 200
    data = response.json()
    assert [line["text"] for line in data["lines"]] == [
        "Hi John.",
        "The deadline is Friday.",
        "Can you send the report?",
    ]

    saved = db.get_line(conn, data["lines"][1]["id"])
    assert saved["text"] == "The deadline is Friday."
    assert saved["session_id"] == data["session_id"]
    title = conn.execute(
        "SELECT title FROM sessions WHERE id = %s", (data["session_id"],)
    ).fetchone()["title"]
    assert title == "meeting.wav"


def test_transcribe_bad_audio(client, conn):
    response = client.post("/transcribe", files={"file": ("bad.wav", b"not audio")})

    assert response.status_code == 400
    assert "Could not read" in response.json()["detail"]
    assert conn.execute("SELECT count(*) AS n FROM sessions").fetchone()["n"] == 0


# ---------- /explain ----------


def test_explain_line_uses_context_and_caches(client, conn, fake_explain):
    session_id = db.create_session(conn)
    ids = [db.add_line(conn, session_id, i, i + 1, f"Line {i}.") for i in range(5)]

    first = client.post("/explain", json={"line_id": ids[4]})
    assert first.status_code == 200
    assert first.json() == {
        "explanation": "Meaning: about 'Line 4.'",
        "line_id": ids[4],
        "cached": False,
    }
    # Ollama got the 3 lines just before it
    assert fake_explain == [("Line 4.", ["Line 1.", "Line 2.", "Line 3."])]

    second = client.post("/explain", json={"line_id": ids[4]})
    assert second.json()["cached"] is True
    assert len(fake_explain) == 1  # Ollama was not asked again


def test_explain_text_is_not_saved(client, conn, fake_explain):
    response = client.post("/explain", json={"text": "Let's touch base."})

    assert response.status_code == 200
    assert response.json()["line_id"] is None
    assert fake_explain == [("Let's touch base.", [])]
    assert conn.execute("SELECT count(*) AS n FROM explanations").fetchone()["n"] == 0


def test_explain_missing_line(client, fake_explain):
    response = client.post("/explain", json={"line_id": 999})
    assert response.status_code == 404


@pytest.mark.parametrize("body", [{}, {"text": "  "}, {"line_id": 1, "text": "Hi."}])
def test_explain_needs_line_id_or_text(client, body):
    response = client.post("/explain", json=body)
    assert response.status_code == 422


def test_explain_when_ollama_is_down(client, monkeypatch):
    def down(text, context_lines, client=None):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "explain", down)
    response = client.post("/explain", json={"text": "Hi."})

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama is not running."


# ---------- /health ----------


def test_health_all_ok(client, monkeypatch):
    monkeypatch.setattr(llm, "check_ollama", lambda client=None: None)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "whisper": "ok",
        "ollama": "ok",
        "database": "ok",
    }


def test_health_shows_ollama_problem(client, monkeypatch):
    def down(client=None):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "check_ollama", down)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["ollama"] == "Ollama is not running."


# ---------- Browser test page ----------


def test_test_page_is_served(client):
    page = client.get("/test/")
    assert page.status_code == 200
    assert "Listen and Explain" in page.text

    worker = client.get("/test/pcm-worker.js")
    assert worker.status_code == 200
    assert "registerProcessor" in worker.text


# ---------- /explain/stream ----------


def read_ndjson(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


@pytest.fixture
def fake_stream(monkeypatch):
    calls = []

    def fake(text, context_lines, client=None):
        calls.append((text, context_lines))
        yield "**Meaning:**"
        yield " about it."

    monkeypatch.setattr(llm, "explain_stream", fake)
    return calls


def test_explain_stream_line_saves_and_caches(client, conn, fake_stream):
    session_id = db.create_session(conn)
    ids = [db.add_line(conn, session_id, i, i + 1, f"Line {i}.") for i in range(5)]

    first = client.post("/explain/stream", json={"line_id": ids[4]})
    assert first.status_code == 200
    assert first.headers["content-type"].startswith("application/x-ndjson")
    assert read_ndjson(first) == [
        {"type": "text", "text": "**Meaning:**"},
        {"type": "text", "text": " about it."},
        {"type": "done", "line_id": ids[4], "cached": False},
    ]
    assert fake_stream == [("Line 4.", ["Line 1.", "Line 2.", "Line 3."])]
    assert db.get_explanation(conn, ids[4]) == "**Meaning:** about it."

    second = client.post("/explain/stream", json={"line_id": ids[4]})
    assert read_ndjson(second) == [
        {"type": "text", "text": "**Meaning:** about it."},
        {"type": "done", "line_id": ids[4], "cached": True},
    ]
    assert len(fake_stream) == 1  # Ollama was not asked again


def test_explain_stream_text_is_not_saved(client, conn, fake_stream):
    response = client.post("/explain/stream", json={"text": "Let's touch base."})
    assert read_ndjson(response)[-1] == {
        "type": "done",
        "line_id": None,
        "cached": False,
    }
    assert conn.execute("SELECT count(*) AS n FROM explanations").fetchone()["n"] == 0


def test_explain_stream_missing_line(client, fake_stream):
    assert client.post("/explain/stream", json={"line_id": 999}).status_code == 404


def test_explain_stream_error_on_the_way(client, conn, monkeypatch):
    def broken(text, context_lines, client=None):
        yield "**Meaning:**"
        raise llm.LLMError("Ollama took too long to answer (over 120 s).")

    monkeypatch.setattr(llm, "explain_stream", broken)
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hi.")

    response = client.post("/explain/stream", json={"line_id": line_id})

    assert read_ndjson(response)[-1]["type"] == "error"
    assert db.get_explanation(conn, line_id) is None  # half answers are not saved
