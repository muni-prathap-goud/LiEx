"""Tests for the MCP tools in app/mcp_server.py.

They use the listen_test database and a fake Ollama.
The tools are called through a real MCP client, connected in-process.
"""

import pytest
from mcp import Client
from starlette.testclient import TestClient

from app import db, llm, mcp_server
from app.config import settings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def test_db(conn, monkeypatch):
    """Point the tools at the test database. `conn` empties it first."""
    monkeypatch.setattr(mcp_server, "db_url", lambda: settings.test_database_url)
    return conn


@pytest.fixture
def meeting(test_db):
    """One session with three lines: one starred, one with a speaker."""
    session_id = db.create_session(test_db, "Weekly sync")
    a = db.add_line(test_db, session_id, 1.0, 3.0, "We ship the app on Friday.")
    db.add_line(test_db, session_id, 65.0, 67.0, "The meetings are too long.")
    c = db.add_line(test_db, session_id, 70.0, 72.0, "Let's circle back next week.")
    db.set_starred(test_db, a, True)
    db.set_speaker(test_db, c, "Anna")
    return session_id


async def call(name: str, args: dict):
    async with Client(mcp_server.server) as client:
        return await client.call_tool(name, args)


def text_of(result) -> str:
    return result.content[0].text


def data_of(result):
    """The JSON answer of a tool. Lists come as {"result": [...]}."""
    data = result.structured_content
    return data["result"] if set(data) == {"result"} else data


def error_of(result) -> str:
    """The SDK puts "Error executing tool <name>: " in front of our message."""
    assert result.is_error
    return text_of(result).split(": ", 1)[-1]


@pytest.mark.anyio
async def test_lists_five_tools():
    async with Client(mcp_server.server) as client:
        tools = await client.list_tools()
    names = sorted(t.name for t in tools.tools)
    assert names == [
        "explain_text",
        "get_transcript",
        "list_words",
        "search_sessions",
        "summarize_session",
    ]


@pytest.mark.anyio
async def test_get_transcript(meeting):
    result = await call("get_transcript", {"session_id": meeting})

    assert not result.is_error
    data = data_of(result)
    assert data["title"] == "Weekly sync"
    assert [line["time"] for line in data["lines"]] == ["0:01", "1:05", "1:10"]
    assert data["lines"][0]["starred"] is True
    assert data["lines"][2]["speaker"] == "Anna"


@pytest.mark.anyio
async def test_get_transcript_missing(test_db):
    result = await call("get_transcript", {"session_id": 999})
    assert error_of(result) == "Session 999 not found."


@pytest.mark.anyio
async def test_search_sessions_finds_word_forms(meeting):
    result = await call("search_sessions", {"query": "meeting"})

    assert not result.is_error
    rows = data_of(result)
    assert len(rows) == 1
    assert rows[0]["text"] == "The meetings are too long."
    assert rows[0]["session_title"] == "Weekly sync"
    assert rows[0]["time"] == "1:05"


@pytest.mark.anyio
async def test_search_sessions_friday(meeting):
    rows = data_of(await call("search_sessions", {"query": "Friday"}))
    assert [r["text"] for r in rows] == ["We ship the app on Friday."]


@pytest.mark.anyio
async def test_search_sessions_empty_query(test_db):
    result = await call("search_sessions", {"query": "  "})
    assert result.is_error


@pytest.mark.anyio
async def test_list_words(test_db):
    session_id = db.create_session(test_db, "Sync")
    db.replace_words(
        test_db,
        session_id,
        [{"phrase": "circle back", "meaning": "Talk again later.", "example": None}],
    )

    rows = data_of(await call("list_words", {"since": "2020-01-01"}))

    assert rows[0]["phrase"] == "circle back"
    assert rows[0]["session_title"] == "Sync"


@pytest.mark.anyio
async def test_explain_text(monkeypatch):
    seen = []

    def fake(text, context_lines, client=None):
        seen.append((text, context_lines))
        return "**Meaning:** Talk later."

    monkeypatch.setattr(llm, "explain", fake)
    result = await call(
        "explain_text", {"text": "Let's circle back.", "context": "We ran late."}
    )

    assert text_of(result) == "**Meaning:** Talk later."
    assert seen == [("Let's circle back.", ["We ran late."])]


@pytest.mark.anyio
async def test_explain_text_ollama_down(monkeypatch):
    def down(text, context_lines, client=None):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "explain", down)
    result = await call("explain_text", {"text": "Hi."})
    assert error_of(result) == "Ollama is not running."


@pytest.mark.anyio
async def test_summarize_session_makes_and_saves(meeting, test_db, monkeypatch):
    monkeypatch.setattr(
        llm, "summarize", lambda lines, starred, client=None: "- Ship Friday."
    )
    monkeypatch.setattr(llm, "extract_words", lambda lines, client=None: [])

    result = await call("summarize_session", {"session_id": meeting})

    assert text_of(result) == "- Ship Friday."
    assert db.get_session(test_db, meeting)["summary"] == "- Ship Friday."


@pytest.mark.anyio
async def test_summarize_session_returns_saved_one(meeting, test_db, monkeypatch):
    db.save_summary(test_db, meeting, "- Saved before.")

    def never(*args, **kwargs):
        raise AssertionError("Ollama must not be called")

    monkeypatch.setattr(llm, "summarize", never)
    result = await call("summarize_session", {"session_id": meeting})
    assert text_of(result) == "- Saved before."


@pytest.mark.anyio
async def test_summarize_session_ollama_down(meeting, monkeypatch):
    def down(*args, **kwargs):
        raise llm.LLMError("Ollama is not running.")

    monkeypatch.setattr(llm, "extract_words", down)
    result = await call("summarize_session", {"session_id": meeting})
    assert error_of(result) == "Ollama is not running."


# ---------- Over HTTP ----------

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}
HEADERS = {"Accept": "application/json, text/event-stream"}


def test_http_endpoint_answers_on_localhost():
    with TestClient(mcp_server.http_app(), base_url="http://127.0.0.1:8765") as client:
        response = client.post("/mcp", json=INIT, headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "listen-and-explain"


def test_http_endpoint_blocks_unknown_host():
    with TestClient(mcp_server.http_app(), base_url="http://evil.example") as client:
        response = client.post("/mcp", json=INIT, headers=HEADERS)
    assert response.status_code in (400, 403, 421)
