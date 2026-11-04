"""Database: tables and queries.

This is the only file that talks to Postgres. Other files call these functions.
Each function does one small job. Every change is saved right away (autocommit).
"""

from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.config import settings

Row = dict[str, Any]

# "IF NOT EXISTS" makes this safe to run every time the server starts.
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  title       TEXT,
  started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  ended_at    TIMESTAMPTZ,
  summary     TEXT,
  memory      TEXT
);

CREATE TABLE IF NOT EXISTS lines (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id  BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  start_sec   DOUBLE PRECISION NOT NULL,
  end_sec     DOUBLE PRECISION NOT NULL,
  text        TEXT NOT NULL,
  speaker     TEXT,
  starred     BOOLEAN NOT NULL DEFAULT false,
  search      TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX IF NOT EXISTS lines_session_idx ON lines (session_id, start_sec);
CREATE INDEX IF NOT EXISTS lines_search_idx  ON lines USING GIN (search);

CREATE TABLE IF NOT EXISTS explanations (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  line_id     BIGINT NOT NULL UNIQUE REFERENCES lines(id) ON DELETE CASCADE,
  explanation TEXT NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS words (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id  BIGINT REFERENCES sessions(id) ON DELETE SET NULL,
  phrase      TEXT NOT NULL,
  meaning     TEXT NOT NULL,
  example     TEXT,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Columns we return for a line. We skip "search": it is only for Postgres.
LINE_COLUMNS = "id, session_id, start_sec, end_sec, text, speaker, starred"


def connect(url: str | None = None) -> psycopg.Connection:
    """Open a connection. Rows come back as dicts, like {"id": 1, "text": "..."}."""
    return psycopg.connect(
        url or settings.database_url, autocommit=True, row_factory=dict_row
    )


def init_db(conn: psycopg.Connection) -> None:
    """Create the tables if they are not there yet."""
    conn.execute(SCHEMA)


# ---------- Sessions ----------


def create_session(conn: psycopg.Connection, title: str | None = None) -> int:
    row = conn.execute(
        "INSERT INTO sessions (title) VALUES (%s) RETURNING id", (title,)
    ).fetchone()
    return row["id"]


def get_session(conn: psycopg.Connection, session_id: int) -> Row | None:
    """Return the session, plus elapsed_sec: seconds since it started."""
    return conn.execute(
        """
        SELECT id, title, started_at, ended_at,
               extract(epoch FROM now() - started_at)::float AS elapsed_sec
        FROM sessions WHERE id = %s
        """,
        (session_id,),
    ).fetchone()


# ---------- Lines ----------


def add_line(
    conn: psycopg.Connection,
    session_id: int,
    start_sec: float,
    end_sec: float,
    text: str,
) -> int:
    row = conn.execute(
        "INSERT INTO lines (session_id, start_sec, end_sec, text)"
        " VALUES (%s, %s, %s, %s) RETURNING id",
        (session_id, start_sec, end_sec, text),
    ).fetchone()
    return row["id"]


def get_line(conn: psycopg.Connection, line_id: int) -> Row | None:
    return conn.execute(
        f"SELECT {LINE_COLUMNS} FROM lines WHERE id = %s", (line_id,)
    ).fetchone()


def get_recent_lines(conn: psycopg.Connection, session_id: int, n: int) -> list[Row]:
    """Return the last n lines of a session, in time order (oldest first)."""
    rows = conn.execute(
        f"""
        SELECT {LINE_COLUMNS} FROM lines WHERE session_id = %s
        ORDER BY start_sec DESC, id DESC LIMIT %s
        """,
        (session_id, n),
    ).fetchall()
    return list(reversed(rows))


def get_lines_before(conn: psycopg.Connection, line_id: int, n: int) -> list[Row]:
    """Return up to n lines just before this line, in the same session.

    The result is in time order (oldest first). Used as context for Explain.
    """
    rows = conn.execute(
        f"""
        SELECT {LINE_COLUMNS} FROM lines
        WHERE session_id = (SELECT session_id FROM lines WHERE id = %(id)s)
          AND (start_sec, id) < (SELECT start_sec, id FROM lines WHERE id = %(id)s)
        ORDER BY start_sec DESC, id DESC
        LIMIT %(n)s
        """,
        {"id": line_id, "n": n},
    ).fetchall()
    return list(reversed(rows))


# ---------- Explanations ----------


def get_explanation(conn: psycopg.Connection, line_id: int) -> str | None:
    row = conn.execute(
        "SELECT explanation FROM explanations WHERE line_id = %s", (line_id,)
    ).fetchone()
    return row["explanation"] if row else None


def save_explanation(conn: psycopg.Connection, line_id: int, explanation: str) -> None:
    """Save the explanation. If this line already has one, replace it."""
    conn.execute(
        """
        INSERT INTO explanations (line_id, explanation) VALUES (%s, %s)
        ON CONFLICT (line_id)
        DO UPDATE SET explanation = EXCLUDED.explanation, created_at = now()
        """,
        (line_id, explanation),
    )


# ---------- Search ----------


def search_lines(conn: psycopg.Connection, query: str, limit: int = 20) -> list[Row]:
    """Find lines that match the words in query. Best matches first.

    websearch_to_tsquery accepts any text, so odd input does not cause an error.
    """
    return conn.execute(
        """
        SELECT l.id, l.session_id, l.start_sec, l.end_sec, l.text, l.speaker, l.starred,
               s.title AS session_title, s.started_at AS session_started_at
        FROM lines l
        JOIN sessions s ON s.id = l.session_id
        WHERE l.search @@ websearch_to_tsquery('english', %(q)s)
        ORDER BY ts_rank(l.search, websearch_to_tsquery('english', %(q)s)) DESC, l.id
        LIMIT %(limit)s
        """,
        {"q": query, "limit": limit},
    ).fetchall()
