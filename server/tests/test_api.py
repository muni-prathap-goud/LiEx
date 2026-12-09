"""Tests for the endpoints in app/api.py.

They use the listen_test database and a fake Ollama.
Whisper is real (on the short test recording).
"""

import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api, claude, db, llm, speakers, stt, summary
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
    body = response.json()
    assert body["stt_engine"] == stt.engine_name()
    assert body["llm_engine"] == llm.engine_name()
    del body["stt_engine"], body["llm_engine"]
    assert body == {
        "status": "ok",
        "stt": "ok",
        "llm": "ok",
        "database": "ok",
        "ollama": "ok",  # for older app versions
    }


def test_health_checks_claude_when_picked(client, monkeypatch):
    monkeypatch.setattr(llm, "settings", replace(llm.settings, llm_provider="claude"))

    def bad_key():
        raise claude.ClaudeError("Claude did not accept the API key.")

    monkeypatch.setattr(claude, "check", bad_key)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["llm"] == "Claude did not accept the API key."
    assert response.json()["llm_engine"].startswith("Claude (")


def test_health_shows_ollama_problem(client, monkeypatch):
    def down(client=None):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "check_ollama", down)
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["llm"] == "Ollama is not running."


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


# ---------- /explain/turn/stream ----------


@pytest.fixture
def fake_turn(monkeypatch):
    calls = []

    def fake(text, speaker, context_lines, client=None):
        calls.append((text, speaker, context_lines))
        yield "In short:"
        yield " plan now."

    monkeypatch.setattr(llm, "explain_turn_stream", fake)
    return calls


def test_explain_turn_joins_lines_in_time_order(client, conn, fake_turn):
    session_id = db.create_session(conn)
    ids = [
        db.add_line(conn, session_id, i, i + 1, f"Line {i}.", speaker="Anna")
        for i in range(6)
    ]

    response = client.post("/explain/turn/stream", json={"line_ids": [ids[5], ids[4]]})

    assert response.status_code == 200
    assert read_ndjson(response) == [
        {"type": "text", "text": "In short:"},
        {"type": "text", "text": " plan now."},
        {"type": "done", "line_id": None, "cached": False},
    ]
    # The lines in time order, the speaker from the lines, the 3 lines before as context
    assert fake_turn == [("Line 4. Line 5.", "Anna", ["Line 1.", "Line 2.", "Line 3."])]
    assert conn.execute("SELECT count(*) AS n FROM explanations").fetchone()["n"] == 0


def test_explain_turn_with_text_and_speaker(client, fake_turn):
    body = {"text": "We should plan now.", "speaker": "Ben"}
    response = client.post("/explain/turn/stream", json=body)

    assert response.status_code == 200
    assert fake_turn == [("We should plan now.", "Ben", [])]


def test_explain_turn_missing_line(client, fake_turn):
    response = client.post("/explain/turn/stream", json={"line_ids": [999]})
    assert response.status_code == 404


def test_explain_turn_lines_from_two_sessions(client, conn, fake_turn):
    first = db.add_line(conn, db.create_session(conn), 0, 1, "Hi.")
    second = db.add_line(conn, db.create_session(conn), 0, 1, "Bye.")

    response = client.post("/explain/turn/stream", json={"line_ids": [first, second]})

    assert response.status_code == 400
    assert fake_turn == []


@pytest.mark.parametrize(
    "body", [{}, {"line_ids": []}, {"text": "  "}, {"line_ids": [1], "text": "Hi."}]
)
def test_explain_turn_needs_lines_or_text(client, body):
    response = client.post("/explain/turn/stream", json=body)
    assert response.status_code == 422


def test_explain_turn_error_on_the_way(client, monkeypatch):
    def broken(text, speaker, context_lines, client=None):
        yield "In short:"
        raise llm.LLMError("Claude is busy right now.")

    monkeypatch.setattr(llm, "explain_turn_stream", broken)

    response = client.post("/explain/turn/stream", json={"text": "Hi there."})

    assert read_ndjson(response)[-1] == {
        "type": "error",
        "message": "Claude is busy right now.",
    }


# ---------- GET /sessions and GET /sessions/{id} ----------


def test_list_sessions_newest_first_with_counts(client, conn):
    old = db.create_session(conn, "Old meeting")
    conn.execute(
        "UPDATE sessions SET started_at = now() - interval '1 day' WHERE id = %s",
        (old,),
    )
    new = db.create_session(conn, "New meeting")
    first = db.add_line(conn, new, 0, 1, "Hi.")
    db.add_line(conn, new, 1, 2, "Bye.")
    db.set_starred(conn, first, True)

    response = client.get("/sessions")

    assert response.status_code == 200
    items = response.json()
    assert [s["id"] for s in items] == [new, old]
    assert items[0]["title"] == "New meeting"
    assert items[0]["line_count"] == 2
    assert items[0]["starred_count"] == 1
    assert items[1]["line_count"] == 0
    assert items[0]["ended_at"] is None
    assert items[0]["gist"] is None  # no summary yet
    assert items[0]["todo_count"] is None


SAVED_SUMMARY = """**Price**
- Cost is 12.50 for one remote.
- The selling price is not final.

**Design**
- Other countries need other plugs.

**Decisions**
- Talk about the price again on Friday.

**To do**
- Send the cost numbers to everyone (Speaker 3, before next meeting)
- Check plug types for Europe (Anna, Friday)
"""


def test_list_sessions_with_summary_gist_todos_and_people(client, conn):
    session_id = db.create_session(conn, "Remote control")
    db.add_line(conn, session_id, 0, 1, "Hi.", speaker="Anna")
    db.add_line(conn, session_id, 1, 2, "Hello.", speaker="Ben")
    db.add_line(conn, session_id, 2, 3, "Ok.", speaker="Anna")
    db.save_summary(conn, session_id, SAVED_SUMMARY)

    item = client.get("/sessions").json()[0]

    assert item["gist"] == "Cost is 12.50 for one remote."
    assert item["todo_count"] == 2
    assert item["speaker_count"] == 2
    assert "summary" not in item  # the list stays small


@pytest.mark.parametrize(
    ("text", "gist", "todos"),
    [
        (None, None, None),
        (SAVED_SUMMARY, "Cost is 12.50 for one remote.", 2),
        ("**Decisions**\n- None.\n\n**To do**\n- None.", None, 0),
        ("**Update**\n* It works now.\n\n**To do**\n* Call Bo", "It works now.", 1),
        ("No one spoke in this session.", None, 0),
    ],
)
def test_summary_overview(text, gist, todos):
    assert summary.overview(text) == (gist, todos)


def test_list_sessions_limit(client, conn):
    for i in range(3):
        db.create_session(conn, f"S{i}")
    assert len(client.get("/sessions", params={"limit": 2}).json()) == 2
    assert client.get("/sessions", params={"limit": 0}).status_code == 422


def test_get_session_with_lines_in_time_order(client, conn):
    session_id = db.create_session(conn, "Weekly sync")
    late = db.add_line(conn, session_id, 5.0, 6.0, "Second.")
    early = db.add_line(conn, session_id, 1.0, 2.0, "First.")
    db.set_speaker(conn, early, "John")

    response = client.get(f"/sessions/{session_id}")

    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "Weekly sync"
    assert data["summary"] is None
    assert data["words"] == []
    assert data["lines"] == [
        {
            "id": early,
            "start": 1.0,
            "end": 2.0,
            "text": "First.",
            "speaker": "John",
            "starred": False,
        },
        {
            "id": late,
            "start": 5.0,
            "end": 6.0,
            "text": "Second.",
            "speaker": None,
            "starred": False,
        },
    ]


def test_get_session_shows_words(client, conn):
    session_id = db.create_session(conn)
    conn.execute(
        "INSERT INTO words (session_id, phrase, meaning, example) VALUES (%s, %s, %s, %s)",
        (session_id, "touch base", "talk again briefly", "Let's touch base on Monday."),
    )
    words = client.get(f"/sessions/{session_id}").json()["words"]
    assert words == [
        {
            "phrase": "touch base",
            "meaning": "talk again briefly",
            "example": "Let's touch base on Monday.",
        }
    ]


def test_get_missing_session(client):
    response = client.get("/sessions/999")
    assert response.status_code == 404
    assert response.json()["detail"] == "Session 999 not found."


# ---------- /lines/{id}/star and /lines/{id}/speaker ----------


def test_star_and_unstar_line(client, conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Deadline is Friday.")

    response = client.post(f"/lines/{line_id}/star", json={"starred": 1})
    assert response.status_code == 200
    assert response.json()["starred"] is True
    assert db.get_line(conn, line_id)["starred"] is True

    client.post(f"/lines/{line_id}/star", json={"starred": 0})
    assert db.get_line(conn, line_id)["starred"] is False


def test_star_missing_line(client):
    assert client.post("/lines/999/star", json={"starred": 1}).status_code == 404


def test_star_needs_a_value(client, conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hi.")
    assert client.post(f"/lines/{line_id}/star", json={}).status_code == 422


def test_tag_and_clear_speaker(client, conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hi.")

    response = client.post(f"/lines/{line_id}/speaker", json={"speaker": "  John "})
    assert response.status_code == 200
    assert response.json()["speaker"] == "John"
    assert db.get_line(conn, line_id)["speaker"] == "John"

    client.post(f"/lines/{line_id}/speaker", json={"speaker": ""})
    assert db.get_line(conn, line_id)["speaker"] is None


def test_speaker_missing_line(client):
    assert (
        client.post("/lines/999/speaker", json={"speaker": "John"}).status_code == 404
    )


def test_speaker_name_too_long(client, conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hi.")
    body = {"speaker": "x" * 61}
    assert client.post(f"/lines/{line_id}/speaker", json=body).status_code == 422


# ---------- /explain_more and /explain_more/stream ----------


def test_explain_more_uses_15_lines_and_replaces_answer(client, conn, fake_explain):
    session_id = db.create_session(conn)
    ids = [db.add_line(conn, session_id, i, i + 1, f"Line {i}.") for i in range(20)]
    db.save_explanation(conn, ids[19], "Old answer.")

    response = client.post("/explain_more", json={"line_id": ids[19]})

    assert response.status_code == 200
    assert response.json() == {
        "explanation": "Meaning: about 'Line 19.'",
        "line_id": ids[19],
        "cached": False,
    }
    text, context = fake_explain[0]
    assert text == "Line 19."
    assert context == [f"Line {i}." for i in range(4, 19)]  # the 15 lines before
    assert db.get_explanation(conn, ids[19]) == "Meaning: about 'Line 19.'"


def test_explain_more_missing_line(client, fake_explain):
    assert client.post("/explain_more", json={"line_id": 999}).status_code == 404
    assert fake_explain == []


def test_explain_more_stream_replaces_answer(client, conn, fake_stream):
    session_id = db.create_session(conn)
    ids = [db.add_line(conn, session_id, i, i + 1, f"Line {i}.") for i in range(3)]
    db.save_explanation(conn, ids[2], "Old answer.")

    response = client.post("/explain_more/stream", json={"line_id": ids[2]})

    assert read_ndjson(response) == [
        {"type": "text", "text": "**Meaning:**"},
        {"type": "text", "text": " about it."},
        {"type": "done", "line_id": ids[2], "cached": False},
    ]
    assert fake_stream == [("Line 2.", ["Line 0.", "Line 1."])]
    assert db.get_explanation(conn, ids[2]) == "**Meaning:** about it."


def test_explain_more_stream_keeps_old_answer_on_error(client, conn, monkeypatch):
    def broken(text, context_lines, client=None):
        yield "**Mea"
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "explain_stream", broken)
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hi.")
    db.save_explanation(conn, line_id, "Old answer.")

    response = client.post("/explain_more/stream", json={"line_id": line_id})

    assert read_ndjson(response)[-1]["type"] == "error"
    assert db.get_explanation(conn, line_id) == "Old answer."


# ---------- GET /words ----------


def add_word(conn, session_id, phrase, days_ago=0):
    conn.execute(
        "INSERT INTO words (session_id, phrase, meaning, example, created_at)"
        " VALUES (%s, %s, 'a meaning', NULL, now() - make_interval(days => %s))",
        (session_id, phrase, days_ago),
    )


def test_list_words_newest_first_with_session_title(client, conn):
    session_id = db.create_session(conn, "Weekly sync")
    add_word(conn, session_id, "old phrase", days_ago=3)
    add_word(conn, session_id, "new phrase")

    response = client.get("/words")

    assert response.status_code == 200
    words = response.json()
    assert [w["phrase"] for w in words] == ["new phrase", "old phrase"]
    assert words[0]["session_title"] == "Weekly sync"
    assert words[0]["meaning"] == "a meaning"
    assert words[0]["example"] is None


def test_list_words_empty(client):
    assert client.get("/words").json() == []


def test_list_words_since_and_limit(client, conn):
    session_id = db.create_session(conn)
    add_word(conn, session_id, "ten days ago", days_ago=10)
    add_word(conn, session_id, "today 1")
    add_word(conn, session_id, "today 2")

    since = (datetime.now() - timedelta(days=2)).date().isoformat()
    recent = client.get("/words", params={"since": since}).json()
    assert {w["phrase"] for w in recent} == {"today 1", "today 2"}

    assert len(client.get("/words", params={"limit": 1}).json()) == 1
    assert client.get("/words", params={"since": "not a date"}).status_code == 422


def test_words_stay_when_session_is_deleted(client, conn):
    session_id = db.create_session(conn, "Gone")
    add_word(conn, session_id, "touch base")
    conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))

    words = client.get("/words").json()
    assert words[0]["phrase"] == "touch base"
    assert words[0]["session_id"] is None
    assert words[0]["session_title"] is None


# ---------- GET /words/today ----------


def test_words_today_new_words_first_and_same_all_day(client, conn):
    session_id = db.create_session(conn)
    add_word(conn, session_id, "shown before", days_ago=9)
    conn.execute("UPDATE words SET last_shown = current_date - 3")
    add_word(conn, session_id, "first", days_ago=5)
    add_word(conn, session_id, "second", days_ago=4)

    picked = client.get("/words/today", params={"count": 2}).json()
    assert [w["phrase"] for w in picked] == ["first", "second"]

    # Asking again on the same day gives the same words.
    again = client.get("/words/today", params={"count": 2}).json()
    assert again == picked


def test_words_today_next_day_brings_other_words(conn):
    session_id = db.create_session(conn)
    for i in range(4):
        add_word(conn, session_id, f"word {i}", days_ago=10 - i)
    day1 = date(2026, 11, 1)

    first = db.words_for_day(conn, day1, 2)
    second = db.words_for_day(conn, day1 + timedelta(days=1), 2)
    third = db.words_for_day(conn, day1 + timedelta(days=2), 2)

    assert [w["phrase"] for w in first] == ["word 0", "word 1"]
    assert [w["phrase"] for w in second] == ["word 2", "word 3"]
    # All words were shown once: the ones shown longest ago come back.
    assert [w["phrase"] for w in third] == ["word 0", "word 1"]


def test_words_today_same_phrase_counts_once(client, conn):
    a = db.create_session(conn)
    b = db.create_session(conn)
    add_word(conn, a, "touch base", days_ago=2)
    add_word(conn, b, "Touch base", days_ago=1)
    add_word(conn, b, "on the same page")

    picked = client.get("/words/today").json()
    assert sorted(w["phrase"].lower() for w in picked) == [
        "on the same page",
        "touch base",
    ]


def test_words_today_adds_words_saved_later_in_the_day(conn):
    session_id = db.create_session(conn)
    add_word(conn, session_id, "early")
    day = date(2026, 11, 5)
    assert len(db.words_for_day(conn, day, 3)) == 1

    add_word(conn, session_id, "later")
    assert {w["phrase"] for w in db.words_for_day(conn, day, 3)} == {"early", "later"}


def test_words_today_says_which_meeting(client, conn):
    session_id = db.create_session(conn, "Weekly team sync")
    add_word(conn, session_id, "circle back")

    word = client.get("/words/today").json()[0]

    assert word["session_id"] == session_id
    assert word["session_title"] == "Weekly team sync"


def test_words_today_empty_and_bad_count(client):
    assert client.get("/words/today").json() == []
    assert client.get("/words/today", params={"count": 0}).status_code == 422


# ---------- /sessions/{id}/stop and the summary ----------


@pytest.fixture
def fake_summarize(monkeypatch):
    """Replace Ollama for the summary. Remember each call."""
    calls = []

    def fake(lines, starred_lines, client=None):
        calls.append((lines, starred_lines))
        return "- Main point."

    monkeypatch.setattr(llm, "summarize", fake)
    return calls


@pytest.fixture
def fake_words(monkeypatch):
    """Replace Ollama for the word list. Remember each call."""
    calls = []

    def fake(lines, client=None):
        calls.append(lines)
        return [
            {"phrase": "circle back", "meaning": "Talk again later.", "example": None}
        ]

    monkeypatch.setattr(llm, "extract_words", fake)
    return calls


def test_stop_ends_session_and_makes_summary(client, conn, fake_summarize, fake_words):
    session_id = db.create_session(conn, "Sync")
    first = db.add_line(conn, session_id, 0.0, 2.0, "We ship on Friday.")
    db.add_line(conn, session_id, 2.0, 4.0, "Anna writes the notes.")
    db.set_starred(conn, first, True)
    db.set_speaker(conn, first, "John")

    response = client.post(f"/sessions/{session_id}/stop")

    assert response.status_code == 200
    assert response.json()["summary_status"] == "working"
    # The test client runs the background job before it returns.
    assert fake_summarize == [
        (
            ["John: We ship on Friday.", "Anna writes the notes."],
            ["John: We ship on Friday."],
        )
    ]
    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["ended_at"] is not None
    assert detail["summary"] == "- Main point."
    assert detail["summary_status"] == "done"
    assert detail["summary_error"] is None


def test_stop_again_does_not_redo_summary(client, conn, fake_summarize, fake_words):
    session_id = db.create_session(conn)
    db.add_line(conn, session_id, 0.0, 2.0, "Hello there.")
    client.post(f"/sessions/{session_id}/stop")

    response = client.post(f"/sessions/{session_id}/stop")

    assert response.json()["summary_status"] == "done"
    assert len(fake_summarize) == 1


def test_stop_empty_session_needs_no_ollama(client, conn, fake_summarize, fake_words):
    session_id = db.create_session(conn)
    client.post(f"/sessions/{session_id}/stop")

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary"] == "No one spoke in this session."
    assert detail["words"] == []
    assert fake_summarize == []
    assert fake_words == []


def test_stop_missing_session(client):
    response = client.post("/sessions/999/stop")
    assert response.status_code == 404
    assert response.json()["detail"] == "Session 999 not found."


def test_stop_summary_fails_then_try_again(client, conn, monkeypatch, fake_words):
    session_id = db.create_session(conn)
    db.add_line(conn, session_id, 0.0, 2.0, "Hello there.")

    def down(lines, starred_lines, client=None):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "summarize", down)
    client.post(f"/sessions/{session_id}/stop")

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary"] is None
    assert detail["summary_status"] == "failed"
    assert detail["summary_error"] == "Ollama is not running."

    monkeypatch.setattr(llm, "summarize", lambda lines, starred, client=None: "- OK.")
    client.post(f"/sessions/{session_id}/stop")

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary"] == "- OK."
    assert detail["summary_status"] == "done"


def test_session_without_stop_has_no_summary(client, conn):
    session_id = db.create_session(conn)
    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary_status"] == "none"


def test_stop_saves_words_without_speaker_names(
    client, conn, fake_summarize, fake_words
):
    session_id = db.create_session(conn)
    line = db.add_line(conn, session_id, 0.0, 2.0, "Let's circle back on Friday.")
    db.set_speaker(conn, line, "John")

    client.post(f"/sessions/{session_id}/stop")

    assert fake_words == [["Let's circle back on Friday."]]
    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["words"] == [
        {"phrase": "circle back", "meaning": "Talk again later.", "example": None}
    ]


def test_stop_words_fail_then_try_again(client, conn, monkeypatch, fake_summarize):
    session_id = db.create_session(conn)
    db.add_line(conn, session_id, 0.0, 2.0, "Let's circle back.")

    def bad_json(lines, client=None):
        raise llm.LLMError("Ollama gave a word list that is not valid JSON, two times.")

    monkeypatch.setattr(llm, "extract_words", bad_json)
    client.post(f"/sessions/{session_id}/stop")

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary_status"] == "failed"
    assert "not valid JSON" in detail["summary_error"]
    assert detail["summary"] is None  # saved last, so "done" means both are ready
    assert fake_summarize == []

    good = [{"phrase": "circle back", "meaning": "Talk later.", "example": "Ok."}]
    monkeypatch.setattr(llm, "extract_words", lambda lines, client=None: good)
    client.post(f"/sessions/{session_id}/stop")
    client.post(f"/sessions/{session_id}/stop")

    detail = client.get(f"/sessions/{session_id}").json()
    assert detail["summary_status"] == "done"
    assert len(detail["words"]) == 1


# ---------- /sessions/{id}/export ----------


def test_export_session_as_text(client, conn):
    session_id = db.create_session(conn, "Weekly sync")
    a = db.add_line(conn, session_id, 5.0, 7.0, "We ship on Friday.")
    db.add_line(conn, session_id, 65.0, 67.0, "Let's circle back.")
    db.set_starred(conn, a, True)
    db.set_speaker(conn, a, "Anna")
    db.save_summary(conn, session_id, "**Release**\n- Ship on Friday.")
    db.replace_words(
        conn,
        session_id,
        [
            {
                "phrase": "circle back",
                "meaning": "Talk later.",
                "example": "Let's circle back.",
            }
        ],
    )

    response = client.get(f"/sessions/{session_id}/export")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert f'filename="listen-{session_id}-' in response.headers["content-disposition"]
    text = response.text
    assert text.startswith("Weekly sync\n")
    assert "SUMMARY\nRelease\n- Ship on Friday." in text  # no ** in a text file
    assert "- circle back: Talk later.\n  Example: Let's circle back." in text
    assert "STARRED LINES\n[0:05] ★ Anna: We ship on Friday." in text
    assert (
        "ALL LINES (2)\n[0:05] ★ Anna: We ship on Friday.\n[1:05] Let's circle back.\n"
        in text
    )


def test_export_empty_session(client, conn):
    session_id = db.create_session(conn)
    text = client.get(f"/sessions/{session_id}/export").text
    assert text.startswith(f"Session {session_id}\n")
    assert "No summary yet." in text
    assert "No lines in this session." in text
    assert "WORDS AND PHRASES" not in text and "STARRED LINES" not in text


def test_export_missing_session(client):
    response = client.get("/sessions/999/export")
    assert response.status_code == 404


# ---------- POST /sessions/{id}/speakers/rename ----------


def test_rename_speaker_everywhere(client, conn):
    session_id = db.create_session(conn)
    other = db.create_session(conn)
    for name in ["Speaker 1", "Speaker 2", "Speaker 1"]:
        db.add_line(conn, session_id, 0.0, 1.0, "Hi.", name)
    db.add_line(conn, other, 0.0, 1.0, "Hi.", "Speaker 1")

    response = client.post(
        f"/sessions/{session_id}/speakers/rename",
        json={"old": "Speaker 1", "new": "  John "},
    )

    assert response.json() == {"changed": 2}
    names = [row["speaker"] for row in db.get_lines(conn, session_id)]
    assert names == ["John", "Speaker 2", "John"]
    # Other sessions keep their names.
    assert db.get_lines(conn, other)[0]["speaker"] == "Speaker 1"


def test_rename_speaker_also_names_new_live_lines(client, conn):
    session_id = db.create_session(conn)
    tracker = speakers.tracker_for(session_id)
    tracker.label(np.array([1.0, 0.0], dtype=np.float32), 3.0)

    client.post(
        f"/sessions/{session_id}/speakers/rename",
        json={"old": "Speaker 1", "new": "John"},
    )
    assert tracker.label(np.array([1.0, 0.0], dtype=np.float32), 3.0) == "John"


def test_rename_speaker_bad_input(client, conn):
    session_id = db.create_session(conn)
    url = f"/sessions/{session_id}/speakers/rename"
    assert client.post(url, json={"old": "Speaker 1", "new": "   "}).status_code == 422
    assert client.post(url, json={"old": "Speaker 1"}).status_code == 422
    missing = client.post(
        "/sessions/999/speakers/rename", json={"old": "A", "new": "B"}
    )
    assert missing.status_code == 404
