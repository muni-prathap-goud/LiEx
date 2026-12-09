"""REST and WebSocket endpoints.

We never log transcript text or explanations.
"""

import asyncio
import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import psycopg
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app import db, export, live, llm, speakers, stt, summary
from app.config import settings

log = logging.getLogger(__name__)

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


MAX_TURN_LINES = 200


class ExplainTurnIn(BaseModel):
    """Everything one person said in a row. Send ONE of these: line_ids (saved lines)
    or text (the phone's own live words). speaker is the name to use in the answer."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"line_ids": [11, 12, 13]},
                {"text": "We should plan for Europe now.", "speaker": "Anna"},
            ]
        }
    )

    line_ids: list[int] | None = Field(default=None, max_length=MAX_TURN_LINES)
    text: str | None = Field(default=None, max_length=20_000)
    speaker: str | None = Field(default=None, max_length=60)

    @model_validator(mode="after")
    def need_one(self) -> "ExplainTurnIn":
        has_lines = bool(self.line_ids)
        has_text = bool(self.text and self.text.strip())
        if has_lines == has_text:
            raise ValueError("Send either line_ids or text, not both and not none.")
        return self


class ExplainOut(BaseModel):
    explanation: str
    line_id: int | None
    cached: bool


class SessionIn(BaseModel):
    title: str | None = None


class SessionOut(BaseModel):
    id: int


class SessionListItem(BaseModel):
    id: int
    title: str | None
    started_at: datetime
    ended_at: datetime | None
    line_count: int
    starred_count: int
    speaker_count: int
    gist: str | None  # the first point of the summary; None if there is no summary yet
    todo_count: int | None  # None if there is no summary yet


class FullLineOut(BaseModel):
    """A line with everything the app shows: star and speaker too."""

    id: int
    start: float
    end: float
    text: str
    speaker: str | None
    starred: bool


class WordOut(BaseModel):
    phrase: str
    meaning: str
    example: str | None


class WordListItem(WordOut):
    id: int
    created_at: datetime
    session_id: int | None
    session_title: str | None


class SessionDetailOut(BaseModel):
    id: int
    title: str | None
    started_at: datetime
    ended_at: datetime | None
    summary: str | None
    summary_status: str  # "none", "working", "done" or "failed"
    summary_error: str | None
    lines: list[FullLineOut]
    words: list[WordOut]


class StopOut(BaseModel):
    id: int
    summary_status: str
    summary_error: str | None


class StarIn(BaseModel):
    starred: bool  # 0 or 1 (or false / true)


class SpeakerIn(BaseModel):
    """An empty name removes the tag."""

    speaker: str | None = Field(default=None, max_length=60)


class LineIdIn(BaseModel):
    line_id: int


def _full_line(row: dict) -> FullLineOut:
    return FullLineOut(
        id=row["id"],
        start=row["start_sec"],
        end=row["end_sec"],
        text=row["text"],
        speaker=row["speaker"],
        starred=row["starred"],
    )


# ---------- /sessions ----------


@router.post("/sessions")
def start_session(conn: Conn, body: SessionIn | None = None) -> SessionOut:
    """Start a new session. The title is optional."""
    title = body.title if body else None
    return SessionOut(id=db.create_session(conn, title=title))


@router.get("/sessions")
def list_sessions(
    conn: Conn, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> list[SessionListItem]:
    """List sessions, newest first."""
    items = []
    for row in db.list_sessions(conn, limit):
        text = row.pop("summary")
        gist, todos = summary.overview(text)
        items.append(SessionListItem(**row, gist=gist, todo_count=todos))
    return items


@router.get("/sessions/{session_id}")
def get_session(session_id: int, conn: Conn) -> SessionDetailOut:
    """One session with all its lines, the summary and the saved words."""
    session = db.get_session(conn, session_id)
    if session is None:
        raise HTTPException(404, f"Session {session_id} not found.")
    return SessionDetailOut(
        id=session["id"],
        title=session["title"],
        started_at=session["started_at"],
        ended_at=session["ended_at"],
        summary=session["summary"],
        **_summary_status(session_id, session["summary"]),
        lines=[_full_line(row) for row in db.get_lines(conn, session_id)],
        words=[WordOut(**row) for row in db.get_words(conn, session_id)],
    )


@router.get("/sessions/{session_id}/export", response_class=PlainTextResponse)
def export_session(session_id: int, conn: Conn) -> PlainTextResponse:
    """The whole session as a plain text file: summary, words and all lines."""
    session = db.get_session(conn, session_id)
    if session is None:
        raise HTTPException(404, f"Session {session_id} not found.")
    text = export.session_text(
        session, db.get_lines(conn, session_id), db.get_words(conn, session_id)
    )
    name = export.file_name(session)
    return PlainTextResponse(
        text, headers={"Content-Disposition": f'attachment; filename="{name}"'}
    )


def _summary_status(session_id: int, saved_summary: str | None) -> dict:
    """Is the summary ready, being made, or did making it fail?"""
    if saved_summary is not None:
        return {"summary_status": "done", "summary_error": None}
    state = summary.job_state(session_id)
    if state is None:
        return {"summary_status": "none", "summary_error": None}
    return {"summary_status": state.status, "summary_error": state.message}


@router.post("/sessions/{session_id}/stop")
def stop_session(
    session_id: int, conn: Conn, url: DbUrl, background: BackgroundTasks
) -> StopOut:
    """End the session and make the summary in the background.

    The answer comes at once. Check GET /sessions/{id} until summary_status is
    "done" or "failed". Safe to call again: after "failed", it tries again.
    """
    if not db.end_session(conn, session_id):
        raise HTTPException(404, f"Session {session_id} not found.")
    saved = db.get_session(conn, session_id)["summary"]
    if saved is None and summary.try_mark_working(session_id):
        background.add_task(summary.run_job, url, session_id)
    return StopOut(id=session_id, **_summary_status(session_id, saved))


# ---------- /words ----------


@router.get("/words")
def list_words(
    conn: Conn,
    since: date | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[WordListItem]:
    """Saved words and phrases from all sessions, newest first.

    since: a day like 2026-11-01. Only words saved on that day or later.
    """
    return [WordListItem(**row) for row in db.list_words(conn, since, limit)]


class TodayWordOut(WordListItem):
    """A word for today: the same fields as in the list, with the meeting it came from."""


@router.get("/words/today")
def words_for_today(
    conn: Conn, count: Annotated[int, Query(ge=1, le=20)] = 5
) -> list[TodayWordOut]:
    """A few saved words to learn today. The same words all day; new ones tomorrow.

    Words never shown come first, then the ones shown longest ago.
    "Today" is the Mac's own date.
    """
    return [TodayWordOut(**row) for row in db.words_for_day(conn, date.today(), count)]


# ---------- /lines/{id}/star and /lines/{id}/speaker ----------


@router.post("/lines/{line_id}/star")
def star_line(line_id: int, body: StarIn, conn: Conn) -> FullLineOut:
    """Star or un-star a line. Starred lines go into the summary."""
    row = db.set_starred(conn, line_id, body.starred)
    if row is None:
        raise HTTPException(404, f"Line {line_id} not found.")
    return _full_line(row)


@router.post("/lines/{line_id}/speaker")
def tag_speaker(line_id: int, body: SpeakerIn, conn: Conn) -> FullLineOut:
    """Tag who said a line. Send an empty name to remove the tag."""
    name = (body.speaker or "").strip() or None
    row = db.set_speaker(conn, line_id, name)
    if row is None:
        raise HTTPException(404, f"Line {line_id} not found.")
    return _full_line(row)


class RenameIn(BaseModel):
    old: str = Field(min_length=1, max_length=60)
    new: str = Field(min_length=1, max_length=60)


class RenameOut(BaseModel):
    changed: int  # how many lines got the new name


@router.post("/sessions/{session_id}/speakers/rename")
def rename_speaker(session_id: int, body: RenameIn, conn: Conn) -> RenameOut:
    """Give one speaker a name on all lines: "Speaker 1" -> "John".

    If the session is still listening, new lines of that voice get the name too.
    """
    new = body.new.strip()
    if not new:
        raise HTTPException(422, "The new name is empty.")
    if db.get_session(conn, session_id) is None:
        raise HTTPException(404, f"Session {session_id} not found.")
    changed = db.rename_speaker(conn, session_id, body.old, new)
    speakers.rename_live(session_id, body.old, new)
    return RenameOut(changed=changed)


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


NDJSON = "application/x-ndjson"


def _ndjson(data: dict) -> str:
    return json.dumps(data) + "\n"


@router.post("/explain/stream")
def explain_stream(body: ExplainIn, conn: Conn, url: DbUrl) -> StreamingResponse:
    """Same as /explain, but the answer comes in pieces while the model writes it.

    The reply has one JSON object per line ("NDJSON"):
      {"type": "text", "text": "a piece"}          (many of these)
      {"type": "done", "line_id": 5, "cached": false}
      {"type": "error", "message": "..."}          (if the model fails on the way)
    """
    line_id = body.line_id
    if line_id is None:
        text, context = body.text or "", []
    else:
        line = db.get_line(conn, line_id)
        if line is None:
            raise HTTPException(404, f"Line {line_id} not found.")
        saved = db.get_explanation(conn, line_id)
        if saved is not None:
            done = {"type": "done", "line_id": line_id, "cached": True}
            pieces = [_ndjson({"type": "text", "text": saved}), _ndjson(done)]
            return StreamingResponse(iter(pieces), media_type=NDJSON)
        before = db.get_lines_before(conn, line_id, settings.explain_context_lines)
        text, context = line["text"], [row["text"] for row in before]

    return _stream_new_answer(text, context, line_id, url)


def _stream_new_answer(
    text: str,
    context: list[str],
    line_id: int | None,
    url: str,
    source: Callable[[], Iterator[str]] | None = None,
) -> StreamingResponse:
    """Ask the language model and send the answer in pieces. Save it only if it is complete.

    source: where the pieces come from. Default: Explain for one sentence.
    """
    if source is None:

        def source() -> Iterator[str]:
            return llm.explain_stream(text, context)

    def pieces() -> Iterator[str]:
        answer = ""
        try:
            for piece in source():
                answer += piece
                yield _ndjson({"type": "text", "text": piece})
        except llm.LLMError as error:
            yield _ndjson({"type": "error", "message": str(error)})
            return
        if line_id is not None:
            # The request's own connection is closed by now, so we open a new one.
            with db.connect(url) as save_conn:
                db.save_explanation(save_conn, line_id, answer.strip())
        yield _ndjson({"type": "done", "line_id": line_id, "cached": False})

    return StreamingResponse(pieces(), media_type=NDJSON)


@router.post("/explain/turn/stream")
def explain_turn_stream(
    body: ExplainTurnIn, conn: Conn, url: DbUrl
) -> StreamingResponse:
    """Explain everything one person said in a row (a "turn"), in pieces.

    Same NDJSON as /explain/stream. The answer has three parts:
    In short, Main point, Tricky phrases. It is not saved.
    """
    speaker = body.speaker
    context: list[str] = []
    if body.line_ids:
        lines = []
        for line_id in dict.fromkeys(body.line_ids):  # keeps the order, drops repeats
            line = db.get_line(conn, line_id)
            if line is None:
                raise HTTPException(404, f"Line {line_id} not found.")
            lines.append(line)
        if len({line["session_id"] for line in lines}) > 1:
            raise HTTPException(400, "All lines must be from the same session.")
        lines.sort(key=lambda line: (line["start_sec"], line["id"]))
        text = " ".join(line["text"].strip() for line in lines)
        speaker = speaker or lines[0]["speaker"]
        before = db.get_lines_before(
            conn, lines[0]["id"], settings.explain_context_lines
        )
        context = [row["text"] for row in before]
    else:
        text = body.text or ""

    def source() -> Iterator[str]:
        return llm.explain_turn_stream(text, speaker, context)

    return _stream_new_answer(text, context, None, url, source)


# ---------- /explain_more ----------


def _line_and_more_context(
    conn: psycopg.Connection, line_id: int
) -> tuple[str, list[str]]:
    """The line's text, and the 15 lines before it (EXPLAIN_MORE_CONTEXT_LINES)."""
    line = db.get_line(conn, line_id)
    if line is None:
        raise HTTPException(404, f"Line {line_id} not found.")
    before = db.get_lines_before(conn, line_id, settings.explain_more_context_lines)
    return line["text"], [row["text"] for row in before]


@router.post("/explain_more")
def explain_more(body: LineIdIn, conn: Conn) -> ExplainOut:
    """Explain a line again, with more lines before it. Replaces the saved answer."""
    text, context = _line_and_more_context(conn, body.line_id)
    answer = _ask_ollama(text, context)
    db.save_explanation(conn, body.line_id, answer)
    return ExplainOut(explanation=answer, line_id=body.line_id, cached=False)


@router.post("/explain_more/stream")
def explain_more_stream(body: LineIdIn, conn: Conn, url: DbUrl) -> StreamingResponse:
    """Same as /explain_more, but the answer comes in pieces (like /explain/stream).

    The old answer is replaced only when the new one is complete.
    """
    text, context = _line_and_more_context(conn, body.line_id)
    return _stream_new_answer(text, context, body.line_id, url)


# ---------- /health ----------


def _check_stt() -> str:
    """Is the speech-to-text model loaded? Loads it if not."""
    try:
        stt.get_model()
    except Exception as error:  # noqa: BLE001 - any load problem goes to /health
        return f"{stt.engine_name()} could not load: {error}"
    return "ok"


def _check_llm() -> str:
    try:
        llm.check_llm()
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
    """Check that speech-to-text, the language model and Postgres are ready."""
    checks = {
        "stt": _check_stt(),
        "llm": _check_llm(),
        "database": _check_database(url),
    }
    all_ok = all(value == "ok" for value in checks.values())
    if not all_ok:
        response.status_code = 503
    return {
        "status": "ok" if all_ok else "error",
        **checks,
        "stt_engine": stt.engine_name(),  # which speech model; not a check
        "llm_engine": llm.engine_name(),  # Claude or Ollama; not a check
        "ollama": checks["llm"],  # same as "llm", for older app versions
    }


# ---------- WS /listen/{session_id} ----------

# Bad frames we refuse. 16-bit audio has 2 bytes per sample.
MAX_FRAME_SEC = 5
MAX_FRAME_BYTES = MAX_FRAME_SEC * stt.SAMPLE_RATE * 2


def pcm_to_samples(data: bytes) -> np.ndarray:
    """16-bit little-endian PCM bytes -> float32 samples between -1 and 1."""
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def frame_problem(data: bytes) -> str | None:
    """Return a message if this audio frame is not usable, else None."""
    if not data:
        return "Empty audio frame."
    if len(data) % 2 != 0:
        return "Bad audio frame. Send 16 kHz, mono, 16-bit PCM."
    if len(data) > MAX_FRAME_BYTES:
        return f"Audio frame is too long. Send at most {MAX_FRAME_SEC} s per frame."
    return None


Heard = list[tuple[live.Sentence, str | None]]  # each new line + its speaker


def hear(
    session_id: int,
    transcriber: live.LiveTranscriber,
    samples: np.ndarray | None,
) -> Heard:
    """New audio in (None = the stream ended), finished lines out, with speakers.

    Slow (VAD, Whisper, voice prints), so call it in a thread.
    """
    nemotron = settings.speaker_detect and settings.speaker_engine == "nemotron"
    if samples is None:
        sentences = transcriber.finish()
        if nemotron:
            speakers.diarizer_for(session_id).finish()
    else:
        if settings.speaker_detect:
            # Saved for the speaker check after Stop. Deleted after that.
            speakers.save_audio(session_id, transcriber.cutter.now_sec, samples)
        if nemotron:
            speakers.diarizer_for(session_id).add(transcriber.cutter.now_sec, samples)
        sentences = transcriber.add_audio(samples)
    if not settings.speaker_detect:
        return [(s, None) for s in sentences]
    if nemotron:
        diarizer = speakers.diarizer_for(session_id)
        return [(s, diarizer.label(s.start, s.end)) for s in sentences]
    tracker = speakers.tracker_for(session_id)
    return [
        (
            s,
            tracker.label(
                speakers.voice_print(transcriber.audio_between(s.start, s.end)),
                s.end - s.start,
            ),
        )
        for s in sentences
    ]


# The quick name while someone talks: a voice print of the last this-many seconds.
QUICK_SPEAKER_SEC = 1.5


def quick_speaker(session_id: int, transcriber: live.LiveTranscriber) -> dict | None:
    """While someone is talking, who is it? A known voice only, from the last 1.5 s.

    The line comes later (after Whisper). This name comes at once, so the phone can
    show it on its own live words. The line's speaker (from the whole sentence) wins.
    """
    if not settings.speaker_detect or not transcriber.cutter.speech_waiting:
        return None
    if settings.speaker_engine == "nemotron":
        now = speakers.diarizer_for(session_id).speaking_now()
        if now is None:
            return None
        start, end, name = now
        return {"type": "speaker", "start": start, "end": end, "speaker": name}
    end = transcriber.cutter.now_sec
    start = end - QUICK_SPEAKER_SEC
    vector = speakers.voice_print(transcriber.audio_between(start, end))
    name = speakers.tracker_for(session_id).match(vector)
    if name is None:
        return None
    return {"type": "speaker", "start": start, "end": end, "speaker": name}


def save_lines(conn: psycopg.Connection, session_id: int, heard: Heard) -> list[dict]:
    """Save each finished sentence as a line. Return the frames to send."""
    frames = []
    for s, speaker in heard:
        line_id = db.add_line(conn, session_id, s.start, s.end, s.text, speaker)
        frames.append(
            {
                "type": "line",
                "id": line_id,
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "speaker": speaker,
            }
        )
    return frames


async def send_frames(ws: WebSocket, frames: list[dict]) -> None:
    for frame in frames:
        await ws.send_json(frame)


async def send_error(ws: WebSocket, message: str) -> None:
    await ws.send_json({"type": "error", "message": message})


@router.websocket("/listen/{session_id}")
async def listen(
    ws: WebSocket,
    session_id: int,
    url: DbUrl,
    speakers_count: Annotated[int | None, Query(alias="speakers", ge=1, le=20)] = None,
) -> None:
    """Live audio in, sentence lines out.

    In:  binary frames of 16 kHz mono 16-bit PCM (about 0.5 s each),
         and the text frame {"type": "stop"} to end.
         ?speakers=3 (optional): how many people talk. Never more speakers than that.
    Out: {"type": "line", ...}, {"type": "speaker", ...} (a quick name while someone
         talks) and {"type": "error", ...}.
    """
    await ws.accept()
    try:
        conn = db.connect(url)
    except psycopg.OperationalError:
        await send_error(ws, DB_DOWN_MESSAGE)
        await ws.close(code=1011)
        return

    try:
        session = db.get_session(conn, session_id)
        if session is None:
            await send_error(ws, f"Session {session_id} not found.")
            await ws.close(code=4404)
            return

        if speakers_count is not None:
            db.set_max_speakers(conn, session_id, speakers_count)
        count = speakers_count or session["max_speakers"]
        if settings.speaker_engine == "nemotron":
            speakers.diarizer_for(session_id, count)
        else:
            speakers.tracker_for(session_id, count)

        # Times continue from the session start, also after a reconnect.
        # The last lines (if any) give Whisper context after a reconnect.
        recent = db.get_recent_lines(conn, session_id, 3)
        transcriber = live.LiveTranscriber(
            start_sec=session["elapsed_sec"],
            context=" ".join(row["text"] for row in recent),
        )
        # Keep the language model loaded while we listen, so Explain does not
        # wait for it. But load it only after the first line is out: loading
        # 7 GB into the graphics chip starves the speech models (measured:
        # the first lines came 20 s late when it loaded at the start).
        first_line = asyncio.Event()
        warm = asyncio.create_task(_keep_model_warm(first_line))
        try:
            await _listen_loop(ws, conn, session_id, transcriber, first_line)
        finally:
            warm.cancel()
    finally:
        conn.close()


def keep_alive_seconds(value: str) -> float | None:
    """'5m' -> 300, '30s' -> 30, '1h' -> 3600, '90' -> 90. None if not clear."""
    units = {"s": 1, "m": 60, "h": 3600}
    value = value.strip().lower()
    try:
        if value and value[-1] in units:
            return float(value[:-1]) * units[value[-1]]
        return float(value)
    except ValueError:
        return None


def keep_warm_every_sec() -> float:
    """Ping Ollama a bit more often than OLLAMA_KEEP_ALIVE, so the model never unloads."""
    seconds = keep_alive_seconds(settings.ollama_keep_alive)
    if seconds is None or seconds <= 0:
        return 240.0
    return max(20.0, seconds * 0.8)


# If nobody talks, load the language model after this long anyway.
WARM_UP_WAIT_SEC = 30.0


async def _keep_model_warm(first_line: asyncio.Event | None = None) -> None:
    """While a live session is open, ask Ollama to keep the model loaded.

    The first load waits for the first line (or WARM_UP_WAIT_SEC). After Stop,
    the pings end. Ollama then unloads the model after OLLAMA_KEEP_ALIVE.
    Claude needs no warm-up, so this does nothing then.
    """
    if llm.uses_claude():
        return
    if first_line is not None:
        try:
            await asyncio.wait_for(first_line.wait(), WARM_UP_WAIT_SEC)
        except TimeoutError:
            pass
    while True:
        await asyncio.to_thread(llm.warm_up)
        await asyncio.sleep(keep_warm_every_sec())


# One 0.5 s audio frame should take well under 0.5 s of work. Log it if it takes longer.
SLOW_FRAME_SEC = 1.0


async def _listen_loop(
    ws: WebSocket,
    conn: psycopg.Connection,
    session_id: int,
    transcriber: live.LiveTranscriber,
    first_line: asyncio.Event | None = None,
) -> None:
    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()

            if message.get("bytes") is not None:
                data = message["bytes"]
                problem = frame_problem(data)
                if problem:
                    await send_error(ws, problem)
                    continue
                # VAD and Whisper are slow, so they run in a separate thread.
                t0 = time.monotonic()
                heard = await asyncio.to_thread(
                    hear, session_id, transcriber, pcm_to_samples(data)
                )
                t1 = time.monotonic()
                await send_frames(ws, save_lines(conn, session_id, heard))
                if heard and first_line is not None:
                    first_line.set()
                hint = await asyncio.to_thread(quick_speaker, session_id, transcriber)
                if hint:
                    await ws.send_json(hint)
                t2 = time.monotonic()
                if t2 - t0 > SLOW_FRAME_SEC:  # counts only, never text
                    log.warning(
                        "slow frame in session %s: hear %.2fs, save+quick name %.2fs",
                        session_id,
                        t1 - t0,
                        t2 - t1,
                    )
                continue

            if _is_stop(message.get("text")):
                heard = await asyncio.to_thread(hear, session_id, transcriber, None)
                await send_frames(ws, save_lines(conn, session_id, heard))
                await ws.close(code=1000)
                return

            await send_error(
                ws, 'Unknown message. Send audio bytes or {"type": "stop"}.'
            )

    except WebSocketDisconnect:
        # The connection dropped. Save what is left in the buffer.
        # We cannot send it now. The client can load it later.
        heard = await asyncio.to_thread(hear, session_id, transcriber, None)
        save_lines(conn, session_id, heard)


def _is_stop(text: str | None) -> bool:
    try:
        return json.loads(text or "").get("type") == "stop"
    except (json.JSONDecodeError, AttributeError):
        return False
