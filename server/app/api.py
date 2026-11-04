"""REST endpoints for Phase 1: /transcribe, /explain, /health.

We never log transcript text or explanations.
"""

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, model_validator

from app import db, llm, stt
from app.config import settings

router = APIRouter()

DB_DOWN_MESSAGE = (
    "Cannot connect to Postgres. Start it with: brew services start postgresql@17"
)


# ---------- Database connection for each request ----------


def get_db_url() -> str:
    """Tests replace this to use the test database."""
    return settings.database_url


DbUrl = Annotated[str, Depends(get_db_url)]


def get_conn(url: DbUrl) -> Iterator[psycopg.Connection]:
    """Open a connection for one request, and close it after."""
    try:
        conn = db.connect(url)
    except psycopg.OperationalError as error:
        raise HTTPException(503, DB_DOWN_MESSAGE) from error
    try:
        yield conn
    finally:
        conn.close()


Conn = Annotated[psycopg.Connection, Depends(get_conn)]


# ---------- Shapes of the data we send and receive ----------


class LineOut(BaseModel):
    id: int
    start: float
    end: float
    text: str


class TranscribeOut(BaseModel):
    session_id: int
    lines: list[LineOut]


class ExplainIn(BaseModel):
    """Send ONE of these: line_id (a saved line) or text (any text)."""

    # Examples for the /docs page. Each one has only one field.
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"line_id": 1}, {"text": "Let's touch base."}]}
    )

    line_id: int | None = None
    text: str | None = None

    @model_validator(mode="after")
    def need_one(self) -> "ExplainIn":
        has_text = bool(self.text and self.text.strip())
        if (self.line_id is None) == (not has_text):
            raise ValueError("Send either line_id or text, not both and not none.")
        return self


class ExplainOut(BaseModel):
    explanation: str
    line_id: int | None
    cached: bool


class SessionIn(BaseModel):
    title: str | None = None


class SessionOut(BaseModel):
    id: int


# ---------- /sessions ----------


@router.post("/sessions")
def start_session(conn: Conn, body: SessionIn | None = None) -> SessionOut:
    """Start a new session. The title is optional."""
    title = body.title if body else None
    return SessionOut(id=db.create_session(conn, title=title))


# ---------- /transcribe ----------


@router.post("/transcribe")
def transcribe(file: Annotated[UploadFile, File()], conn: Conn) -> TranscribeOut:
    """Turn an uploaded audio file into lines. Save them as a new session."""
    suffix = Path(file.filename or "").suffix or ".wav"
    # The temp file is deleted when this block ends. We keep only the text.
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp.flush()
        try:
            sentences = stt.transcribe_file(tmp.name)
        except stt.AudioError as error:
            raise HTTPException(400, str(error)) from error

    # Save the session and all its lines together, or nothing at all.
    with conn.transaction():
        session_id = db.create_session(conn, title=file.filename)
        lines = [
            LineOut(
                id=db.add_line(conn, session_id, s.start, s.end, s.text),
                start=s.start,
                end=s.end,
                text=s.text,
            )
            for s in sentences
        ]
    return TranscribeOut(session_id=session_id, lines=lines)


# ---------- /explain ----------


def _ask_ollama(text: str, context_lines: list[str]) -> str:
    try:
        return llm.explain(text, context_lines)
    except llm.LLMError as error:
        raise HTTPException(503, str(error)) from error


@router.post("/explain")
def explain(body: ExplainIn, conn: Conn) -> ExplainOut:
    """Explain a saved line (with the lines before it), or any text."""
    if body.line_id is None:
        answer = _ask_ollama(body.text or "", [])
        return ExplainOut(explanation=answer, line_id=None, cached=False)

    line = db.get_line(conn, body.line_id)
    if line is None:
        raise HTTPException(404, f"Line {body.line_id} not found.")

    saved = db.get_explanation(conn, body.line_id)
    if saved is not None:
        return ExplainOut(explanation=saved, line_id=body.line_id, cached=True)

    before = db.get_lines_before(conn, body.line_id, settings.explain_context_lines)
    answer = _ask_ollama(line["text"], [row["text"] for row in before])
    db.save_explanation(conn, body.line_id, answer)
    return ExplainOut(explanation=answer, line_id=body.line_id, cached=False)


# ---------- /health ----------


def _check_whisper() -> str:
    try:
        stt.get_model()
        return "ok"
    except Exception:  # noqa: BLE001 - any load error means "not ready"
        return f"Whisper model {settings.whisper_model} could not load."


def _check_ollama() -> str:
    try:
        llm.check_ollama()
        return "ok"
    except llm.LLMError as error:
        return str(error)


def _check_database(url: str) -> str:
    try:
        with db.connect(url) as conn:
            conn.execute("SELECT 1")
        return "ok"
    except psycopg.OperationalError:
        return DB_DOWN_MESSAGE


@router.get("/health")
def health(response: Response, url: DbUrl) -> dict[str, str]:
    """Check that Whisper, Ollama and Postgres are ready."""
    checks = {
        "whisper": _check_whisper(),
        "ollama": _check_ollama(),
        "database": _check_database(url),
    }
    all_ok = all(value == "ok" for value in checks.values())
    if not all_ok:
        response.status_code = 503
    return {"status": "ok" if all_ok else "error", **checks}
