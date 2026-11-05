"""End-of-session work: make the summary and save it.

Used by POST /sessions/{id}/stop (in the background) and later by the MCP tool.
We never print the lines or the summary.
"""

import threading
from dataclasses import dataclass

import psycopg

from app import db, llm

EMPTY_SUMMARY = "No one spoke in this session."


def _line_for_summary(row: dict) -> str:
    """Add the speaker name if the user tagged it: "John: We ship on Friday." """
    return f"{row['speaker']}: {row['text']}" if row["speaker"] else row["text"]


def create_summary(conn: psycopg.Connection, session_id: int) -> str:
    """Make the summary of one session with Ollama, save it, and return it.

    Raises llm.LLMError if Ollama fails. Then nothing is saved.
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


# ---------- Background jobs ----------
# The state is kept in memory. After a server restart it is gone, which is fine:
# the phone can ask again with POST /stop, and a saved summary is never lost.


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
    """Make the summary in the background. Call try_mark_working first."""
    try:
        with db.connect(db_url) as conn:
            create_summary(conn, session_id)
    except llm.LLMError as error:
        _finish(session_id, JobState("failed", str(error)))
    except psycopg.Error:
        _finish(
            session_id, JobState("failed", "Could not save the summary in Postgres.")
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
