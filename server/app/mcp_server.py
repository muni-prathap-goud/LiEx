"""MCP server: lets an AI app ask about my meetings.

It runs inside the main server at /mcp (streamable HTTP). Use only local apps
(MCP Inspector, LM Studio), so meeting text never leaves this Mac.

All tools are read-only, except summarize_session, which saves the summary.
Tools run in a thread, because Ollama and Postgres calls can take a while,
and live listening must not stop while a tool works.
We never print lines, words or answers.
"""

from datetime import date, datetime
from typing import Any

import anyio
import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from app import db, llm, summary
from app.config import settings

server = MCPServer(
    name="listen-and-explain",
    instructions=(
        "Tools for my saved meetings (sessions). Each session has lines with times. "
        "Use search_sessions to find what was said about a topic, get_transcript "
        "for all lines of one session, and summarize_session for its summary."
    ),
)


def db_url() -> str:
    """Tests replace this to use the test database."""
    return settings.database_url


def _clock(seconds: float) -> str:
    """Seconds from the session start → "m:ss" or "h:mm:ss"."""
    total = max(0, int(seconds))
    h, m, s = total // 3600, (total % 3600) // 60, total % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _connect() -> psycopg.Connection:
    try:
        return db.connect(db_url())
    except psycopg.OperationalError as error:
        raise ToolError(
            "Cannot connect to Postgres. Start it with: brew services start postgresql@17"
        ) from error


def _line(row: dict) -> dict[str, Any]:
    return {
        "line_id": row["id"],
        "time": _clock(row["start_sec"]),
        "start_sec": round(row["start_sec"], 1),
        "speaker": row["speaker"],
        "starred": row["starred"],
        "text": row["text"],
    }


# ---------- The work (plain functions, run in a thread) ----------


def _explain_text(text: str, context: str | None) -> str:
    if not text.strip():
        raise ToolError("Send some text to explain.")
    try:
        return llm.explain(text, [context] if context and context.strip() else [])
    except llm.LLMError as error:
        raise ToolError(str(error)) from error


def _get_transcript(session_id: int) -> dict[str, Any]:
    with _connect() as conn:
        session = db.get_session(conn, session_id)
        if session is None:
            raise ToolError(f"Session {session_id} not found.")
        rows = db.get_lines(conn, session_id)
    return {
        "session_id": session_id,
        "title": session["title"],
        "started_at": _iso(session["started_at"]),
        "ended_at": _iso(session["ended_at"]),
        "lines": [_line(row) for row in rows],
    }


def _summarize_session(session_id: int) -> str:
    with _connect() as conn:
        session = db.get_session(conn, session_id)
        if session is None:
            raise ToolError(f"Session {session_id} not found.")
        if session["summary"] is not None:
            return session["summary"]

    # Same job as POST /stop: words first, then the summary.
    if not summary.try_mark_working(session_id):
        raise ToolError("The summary is being made right now. Ask again in a minute.")
    summary.run_job(db_url(), session_id)

    state = summary.job_state(session_id)
    if state is not None:  # the job failed
        raise ToolError(state.message or "Could not make the summary.")
    with _connect() as conn:
        return db.get_session(conn, session_id)["summary"]


def _search_sessions(query: str, limit: int) -> list[dict[str, Any]]:
    if not query.strip():
        raise ToolError("Send some words to search for.")
    with _connect() as conn:
        rows = db.search_lines(conn, query, max(1, min(limit, 50)))
    return [
        {
            "session_id": row["session_id"],
            "session_title": row["session_title"],
            "session_started_at": _iso(row["session_started_at"]),
            **_line(row),
        }
        for row in rows
    ]


def _list_words(since: date | None, limit: int) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = db.list_words(conn, since, max(1, min(limit, 500)))
    return [
        {
            "phrase": row["phrase"],
            "meaning": row["meaning"],
            "example": row["example"],
            "saved_at": _iso(row["created_at"]),
            "session_id": row["session_id"],
            "session_title": row["session_title"],
        }
        for row in rows
    ]


# ---------- The tools ----------


@server.tool()
async def explain_text(text: str, context: str | None = None) -> str:
    """Explain any English text in simple English: meaning, tricky words, one example.

    context: optional lines said just before it, to help with the meaning.
    """
    return await anyio.to_thread.run_sync(_explain_text, text, context)


@server.tool()
async def summarize_session(session_id: int) -> str:
    """The summary of one session, by topic, with decisions and to-dos.

    If the session has no summary yet, it is made now (this can take 1 to 2
    minutes) and saved, together with the session's word list.
    """
    return await anyio.to_thread.run_sync(_summarize_session, session_id)


@server.tool()
async def get_transcript(session_id: int) -> dict[str, Any]:
    """All lines of one session in time order, with time, speaker and star."""
    return await anyio.to_thread.run_sync(_get_transcript, session_id)


@server.tool()
async def search_sessions(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Find lines in all sessions that match the words in query. Best matches first.

    Word forms match too ("meeting" finds "meetings"). Each result has the
    session title and the time in the session. limit: 1 to 50.
    """
    return await anyio.to_thread.run_sync(_search_sessions, query, limit)


@server.tool()
async def list_words(
    since: date | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    """Saved words and phrases from all sessions, newest first.

    since: only words saved on this day or later, like 2026-11-01. limit: 1 to 500.
    """
    return await anyio.to_thread.run_sync(_list_words, since, limit)


# ---------- HTTP ----------


def http_app():
    """The /mcp endpoint, to add to the main FastAPI app.

    Stateless + JSON answers: each call stands alone, which is simple and works
    well through Tailscale. Only the hosts below may call it (this blocks
    "DNS rebinding" attacks from web pages).
    """
    extra = [h.strip() for h in settings.mcp_allowed_hosts.split(",") if h.strip()]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", *extra],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            *(f"https://{h}" for h in extra),
        ],
    )
    return server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=security,
    )
