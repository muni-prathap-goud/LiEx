"""End-of-session work: make the word list and the summary, and save them.

Used by POST /sessions/{id}/stop (in the background) and later by the MCP tool.
We never print the lines, the words or the summary.
"""

import threading
from dataclasses import dataclass

import psycopg

from app import db, llm, speakers
from app.config import settings

EMPTY_SUMMARY = "No one spoke in this session."

# The fixed blocks at the end of a summary. Every other **bold** block is a topic.
END_BLOCKS = {"decisions", "to do", "starred lines"}


def _blocks(summary: str) -> list[tuple[str, list[str]]]:
    """Split a summary into (block name, points). "None." points are dropped.

    "**Price**\n- Cost is 12.50." -> [("Price", ["Cost is 12.50."])]
    """
    blocks: list[tuple[str, list[str]]] = []
    for raw in summary.split("\n"):
        line = raw.strip()
        if line.startswith("**") and line.endswith("**") and len(line) > 4:
            blocks.append((line.strip("*").strip(), []))
        elif blocks and line.startswith(("-", "*", "•")):
            point = line.lstrip("-*• ").strip()
            if point and point.lower() != "none.":
                blocks[-1][1].append(point)
    return blocks


def overview(summary: str | None) -> tuple[str | None, int | None]:
    """For the meetings list: the first point of the first topic, and how many to-dos.

    Both are None when there is no summary yet. Read from the saved text: no new AI call.
    """
    if not summary:
        return None, None
    blocks = _blocks(summary)
    gist = next(
        (
            points[0]
            for name, points in blocks
            if name.lower() not in END_BLOCKS and points
        ),
        None,
    )
    todos = sum(len(points) for name, points in blocks if name.lower() == "to do")
    return gist, todos


def _line_for_summary(row: dict) -> str:
    """Add the speaker name if the user tagged it: "John: We ship on Friday." """
    return f"{row['speaker']}: {row['text']}" if row["speaker"] else row["text"]


def create_summary(conn: psycopg.Connection, session_id: int) -> str:
    """Make the summary of one session with the language model, save it, and return it.

    Raises llm.LLMError if the language model fails. Then nothing is saved.
    """
    rows = db.get_lines(conn, session_id)
    if not rows:
        summary = EMPTY_SUMMARY
    else:
        lines = [_line_for_summary(row) for row in rows]
        starred = [_line_for_summary(row) for row in rows if row["starred"]]
        summary = llm.summarize(lines, starred)
    db.save_summary(conn, session_id, summary)
    return summary


def create_words(conn: psycopg.Connection, session_id: int) -> list[dict]:
    """Find words and phrases to learn, save them, and return them.

    Old words of this session are replaced. Raises llm.LLMError if the language model fails.
    """
    rows = db.get_lines(conn, session_id)
    # Only the text, no speaker names: names are not words to learn.
    words = llm.extract_words([row["text"] for row in rows]) if rows else []
    db.replace_words(conn, session_id, words)
    return words


def finish_session(conn: psycopg.Connection, session_id: int) -> None:
    """Speakers first (the summary uses their names), then words, then the summary.
    The summary is saved last, so a saved summary means all are done.
    If anything fails, POST /stop does it again.
    """
    if settings.speaker_detect:
        speakers.fix_speakers(conn, session_id)
    create_words(conn, session_id)
    create_summary(conn, session_id)


# ---------- Background jobs ----------
# The state is kept in memory. After a server restart it is gone, which is fine:
# the phone can ask again with POST /stop, and saved work is never lost.


@dataclass
class JobState:
    status: str  # "working" or "failed"
    message: str | None = None


_jobs: dict[int, JobState] = {}
_lock = threading.Lock()


def job_state(session_id: int) -> JobState | None:
    with _lock:
        return _jobs.get(session_id)


def try_mark_working(session_id: int) -> bool:
    """Mark the job as started. False if one is already running for this session."""
    with _lock:
        state = _jobs.get(session_id)
        if state and state.status == "working":
            return False
        _jobs[session_id] = JobState("working")
        return True


def run_job(db_url: str, session_id: int) -> None:
    """Make the words and the summary in the background. Call try_mark_working first."""
    try:
        with db.connect(db_url) as conn:
            finish_session(conn, session_id)
    except llm.LLMError as error:
        _finish(session_id, JobState("failed", str(error)))
    except psycopg.Error:
        _finish(
            session_id, JobState("failed", "Could not save the results in Postgres.")
        )
    except Exception:  # noqa: BLE001 - any other error must not leave "working" forever
        _finish(
            session_id,
            JobState("failed", "Something went wrong while making the summary."),
        )
    else:
        _finish(session_id, None)


def _finish(session_id: int, state: JobState | None) -> None:
    with _lock:
        if state is None:
            _jobs.pop(session_id, None)
        else:
            _jobs[session_id] = state
