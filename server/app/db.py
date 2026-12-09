"""Database: tables and queries.

This is the only file that talks to Postgres. Other files call these functions.
Each function does one small job. Every change is saved right away (autocommit).
"""

from datetime import date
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

-- The day this word was last in "Words for today". Added in Phase 5.
ALTER TABLE words ADD COLUMN IF NOT EXISTS last_shown DATE;

-- How many people talk (the user picks it before Listen). NULL = not sure.
ALTER TABLE sessions ADD COLUMN IF NOT EXISTS max_speakers INT;

-- The speaker label a line got live. The check after Stop may change `speaker`,
-- but never this one, so the two can be compared.
ALTER TABLE lines ADD COLUMN IF NOT EXISTS speaker_live TEXT;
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
        SELECT id, title, started_at, ended_at, summary, max_speakers,
               extract(epoch FROM now() - started_at)::float AS elapsed_sec
        FROM sessions WHERE id = %s
        """,
        (session_id,),
    ).fetchone()


def set_max_speakers(
    conn: psycopg.Connection, session_id: int, count: int | None
) -> None:
    """How many people talk in this session. None = not sure."""
    conn.execute(
        "UPDATE sessions SET max_speakers = %s WHERE id = %s", (count, session_id)
    )


def end_session(conn: psycopg.Connection, session_id: int) -> bool:
    """Set ended_at. If it is already set, keep the first end time.

    Returns False if there is no such session.
    """
    row = conn.execute(
        "UPDATE sessions SET ended_at = coalesce(ended_at, now())"
        " WHERE id = %s RETURNING id",
        (session_id,),
    ).fetchone()
    return row is not None


def save_summary(conn: psycopg.Connection, session_id: int, summary: str) -> None:
    conn.execute(
        "UPDATE sessions SET summary = %s WHERE id = %s", (summary, session_id)
    )


def list_sessions(conn: psycopg.Connection, limit: int = 50) -> list[Row]:
    """Return sessions, newest first, with the summary and how many lines, stars and
    speakers each has."""
    return conn.execute(
        """
        SELECT s.id, s.title, s.started_at, s.ended_at, s.summary,
               count(l.id)::int AS line_count,
               count(l.id) FILTER (WHERE l.starred)::int AS starred_count,
               count(DISTINCT l.speaker)::int AS speaker_count
        FROM sessions s
        LEFT JOIN lines l ON l.session_id = s.id
        GROUP BY s.id
        ORDER BY s.started_at DESC, s.id DESC
        LIMIT %s
        """,
        (limit,),
    ).fetchall()


# ---------- Lines ----------


def add_line(
    conn: psycopg.Connection,
    session_id: int,
    start_sec: float,
    end_sec: float,
    text: str,
    speaker: str | None = None,
) -> int:
    row = conn.execute(
        "INSERT INTO lines (session_id, start_sec, end_sec, text, speaker, speaker_live)"
        " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
        (session_id, start_sec, end_sec, text, speaker, speaker),
    ).fetchone()
    return row["id"]


def get_line(conn: psycopg.Connection, line_id: int) -> Row | None:
    return conn.execute(
        f"SELECT {LINE_COLUMNS} FROM lines WHERE id = %s", (line_id,)
    ).fetchone()


def get_lines(conn: psycopg.Connection, session_id: int) -> list[Row]:
    """Return all lines of a session, in time order (oldest first)."""
    return conn.execute(
        f"""
        SELECT {LINE_COLUMNS} FROM lines WHERE session_id = %s
        ORDER BY start_sec, id
        """,
        (session_id,),
    ).fetchall()


def set_starred(conn: psycopg.Connection, line_id: int, starred: bool) -> Row | None:
    """Star or un-star a line. Return the line, or None if it does not exist."""
    return conn.execute(
        f"UPDATE lines SET starred = %s WHERE id = %s RETURNING {LINE_COLUMNS}",
        (starred, line_id),
    ).fetchone()


def set_speaker(
    conn: psycopg.Connection, line_id: int, speaker: str | None
) -> Row | None:
    """Tag who said a line (None removes the tag). Return the line, or None."""
    return conn.execute(
        f"UPDATE lines SET speaker = %s WHERE id = %s RETURNING {LINE_COLUMNS}",
        (speaker, line_id),
    ).fetchone()


def set_speakers(
    conn: psycopg.Connection, changes: list[tuple[int, str | None]]
) -> None:
    """Set the speaker of many lines at once: [(line_id, speaker), ...]."""
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "UPDATE lines SET speaker = %s WHERE id = %s",
            [(speaker, line_id) for line_id, speaker in changes],
        )


def rename_speaker(
    conn: psycopg.Connection, session_id: int, old: str, new: str
) -> int:
    """Change every line of `old` in this session to `new`. Return how many."""
    cur = conn.execute(
        "UPDATE lines SET speaker = %s WHERE session_id = %s AND speaker = %s",
        (new, session_id, old),
    )
    return cur.rowcount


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


# ---------- Words ----------


def get_words(conn: psycopg.Connection, session_id: int) -> list[Row]:
    """Return the saved words and phrases of a session (filled in Phase 4)."""
    return conn.execute(
        """
        SELECT id, phrase, meaning, example, created_at FROM words
        WHERE session_id = %s ORDER BY id
        """,
        (session_id,),
    ).fetchall()


def replace_words(conn: psycopg.Connection, session_id: int, words: list[dict]) -> None:
    """Save the words of a session. Old words of this session are removed first,
    so making the list again does not save words twice.
    """
    with conn.transaction():
        conn.execute("DELETE FROM words WHERE session_id = %s", (session_id,))
        for w in words:
            conn.execute(
                "INSERT INTO words (session_id, phrase, meaning, example)"
                " VALUES (%s, %s, %s, %s)",
                (session_id, w["phrase"], w["meaning"], w.get("example")),
            )


def list_words(
    conn: psycopg.Connection, since: date | None = None, limit: int = 100
) -> list[Row]:
    """Return saved words from all sessions, newest first.

    since: only words saved on this day or later. Also used by the MCP tool later.
    """
    return conn.execute(
        """
        SELECT w.id, w.phrase, w.meaning, w.example, w.created_at,
               w.session_id, s.title AS session_title
        FROM words w
        LEFT JOIN sessions s ON s.id = w.session_id
        WHERE %(since)s::date IS NULL OR w.created_at >= %(since)s::date
        ORDER BY w.created_at DESC, w.id DESC
        LIMIT %(limit)s
        """,
        {"since": since, "limit": limit},
    ).fetchall()


# The same phrase can be saved in two meetings. lower(phrase) makes them one word.
_TODAY_WORDS = """
    SELECT DISTINCT ON (lower(w.phrase)) w.id, w.phrase, w.meaning, w.example,
           w.created_at, w.session_id, s.title AS session_title
    FROM words w
    LEFT JOIN sessions s ON s.id = w.session_id
    WHERE w.last_shown = %(day)s
    ORDER BY lower(w.phrase), w.id
"""

# Words not shown yet come first (oldest saved first), then the ones shown
# longest ago. For a phrase saved twice, the newer last_shown counts.
_NEXT_WORDS = """
    SELECT p FROM (
      SELECT DISTINCT ON (lower(phrase)) lower(phrase) AS p, last_shown, created_at, id
      FROM words
      WHERE lower(phrase) NOT IN (
        SELECT lower(phrase) FROM words WHERE last_shown = %(day)s
      )
      ORDER BY lower(phrase), last_shown DESC NULLS LAST, id
    ) AS one_per_phrase
    ORDER BY last_shown NULLS FIRST, created_at, id
    LIMIT %(n)s
"""


def words_for_day(conn: psycopg.Connection, day: date, count: int) -> list[Row]:
    """Pick up to `count` words to learn on this day.

    The pick is saved (last_shown = day), so it stays the same all day.
    If the day has fewer than `count` words (new words came later), more are added.
    """
    with conn.transaction():
        # Only one pick at a time, so two calls at once do not pick 10 words.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('words_for_day'))")
        shown = conn.execute(_TODAY_WORDS, {"day": day}).fetchall()
        missing = count - len(shown)
        if missing > 0:
            phrases = [
                row["p"]
                for row in conn.execute(
                    _NEXT_WORDS, {"day": day, "n": missing}
                ).fetchall()
            ]
            if phrases:
                conn.execute(
                    "UPDATE words SET last_shown = %s WHERE lower(phrase) = ANY(%s)",
                    (day, phrases),
                )
                shown = conn.execute(_TODAY_WORDS, {"day": day}).fetchall()
    return shown[:count]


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
