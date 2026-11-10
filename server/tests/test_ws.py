"""Tests for WS /listen/{session_id}.

We send a test recording in 0.5 s frames of raw 16-bit PCM,
the same format the browser and iPhone send.
"""

import asyncio
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import api, db, live, llm, speakers
from app.config import settings
from app.main import app
from app.stt import SAMPLE_RATE, load_audio_file

AUDIO = Path(__file__).parent / "audio" / "three_sentences.wav"
FRAME = SAMPLE_RATE // 2  # 0.5 s


@pytest.fixture
def warm_ups(monkeypatch):
    """Count model warm-ups, instead of loading the real model in tests."""
    calls = []
    monkeypatch.setattr(llm, "warm_up", lambda client=None: calls.append(1))
    return calls


@pytest.fixture
def client(conn, warm_ups):
    app.dependency_overrides[api.get_db_url] = lambda: settings.test_database_url
    yield TestClient(app)
    app.dependency_overrides.clear()


def pcm_frames(path: Path) -> list[bytes]:
    """Read a file and cut it into 0.5 s frames of 16-bit PCM bytes."""
    audio = load_audio_file(path)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    return [pcm[i : i + FRAME].tobytes() for i in range(0, pcm.size, FRAME)]


def receive_until_closed(ws, quick_names: bool = False) -> list[dict]:
    """All frames until the server closes. The quick "speaker" frames only if asked."""
    frames = []
    try:
        while True:
            frame = ws.receive_json()
            if quick_names or frame["type"] != "speaker":
                frames.append(frame)
    except WebSocketDisconnect:
        return frames


def plain(text: str) -> str:
    return text.lower().rstrip(".?!")


def test_stream_audio_and_get_lines(client, conn):
    session_id = db.create_session(conn)

    with client.websocket_connect(f"/listen/{session_id}") as ws:
        for frame in pcm_frames(AUDIO):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws)

    assert [f["type"] for f in frames] == ["line", "line", "line"]
    texts = [plain(f["text"]) for f in frames]
    assert texts[:2] == ["hi john", "the deadline is friday"]
    # "a report" or "the report": the engines differ on this computer voice.
    assert texts[2].startswith("can you send") and texts[2].endswith("report")
    # Each line is saved, with the same id and text
    for f in frames:
        saved = db.get_line(conn, f["id"])
        assert saved["text"] == f["text"]
        assert saved["session_id"] == session_id
        assert saved["start_sec"] == f["start"]


def test_line_times_continue_from_session_start(client, conn):
    session_id = db.create_session(conn)
    # Pretend the session started 60 s ago (for example, before a reconnect).
    conn.execute(
        "UPDATE sessions SET started_at = now() - interval '60 seconds' WHERE id = %s",
        (session_id,),
    )

    with client.websocket_connect(f"/listen/{session_id}") as ws:
        for frame in pcm_frames(AUDIO):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws)

    assert 59.0 < frames[0]["start"] < 62.0


def test_unknown_session(client):
    with client.websocket_connect("/listen/999") as ws:
        frames = receive_until_closed(ws)
    assert frames == [{"type": "error", "message": "Session 999 not found."}]


def test_bad_frames_get_error_but_stream_goes_on(client, conn):
    session_id = db.create_session(conn)

    with client.websocket_connect(f"/listen/{session_id}") as ws:
        ws.send_bytes(b"\x01\x02\x03")  # odd number of bytes
        assert ws.receive_json()["type"] == "error"
        ws.send_text("hello")
        assert ws.receive_json()["type"] == "error"

        for frame in pcm_frames(AUDIO):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws)

    assert [f["type"] for f in frames] == ["line", "line", "line"]


class DroppingSocket:
    """A fake connection: sends the audio frames, then drops (no stop)."""

    def __init__(self, frames: list[bytes]) -> None:
        self.messages = [{"type": "websocket.receive", "bytes": f} for f in frames]
        self.messages.append({"type": "websocket.disconnect", "code": 1006})
        self.sent: list[dict] = []

    async def receive(self) -> dict:
        return self.messages.pop(0)

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


def test_lines_are_saved_when_connection_drops(conn):
    # The test client cancels the server when it closes, so it cannot test this.
    # We call the loop directly with a fake connection instead.
    session_id = db.create_session(conn)
    socket = DroppingSocket(pcm_frames(AUDIO))

    asyncio.run(api._listen_loop(socket, conn, session_id, live.LiveTranscriber()))

    count = conn.execute(
        "SELECT count(*) AS n FROM lines WHERE session_id = %s", (session_id,)
    ).fetchone()["n"]
    assert count == 3


# ---------- Keep the language model warm while listening ----------


def test_model_is_warmed_up_after_the_first_line(client, conn, warm_ups):
    session_id = db.create_session(conn)
    with client.websocket_connect(f"/listen/{session_id}") as ws:
        for frame in pcm_frames(AUDIO):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        receive_until_closed(ws)
    assert len(warm_ups) >= 1


def test_model_is_not_warmed_up_before_any_line(client, conn, warm_ups):
    # Loading the language model at the start starved the speech models.
    session_id = db.create_session(conn)
    with client.websocket_connect(f"/listen/{session_id}") as ws:
        ws.send_json({"type": "stop"})
        receive_until_closed(ws)
    assert warm_ups == []


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("5m", 300), ("30s", 30), ("1h", 3600), ("90", 90), ("-1", -1), ("soon", None)],
)
def test_keep_alive_seconds(value, seconds):
    assert api.keep_alive_seconds(value) == seconds


def test_keep_warm_pings_before_the_model_unloads(monkeypatch):
    monkeypatch.setattr(api, "settings", replace(settings, ollama_keep_alive="5m"))
    assert api.keep_warm_every_sec() == 240  # 4 min, before the 5 min run out
    monkeypatch.setattr(api, "settings", replace(settings, ollama_keep_alive="-1"))
    assert api.keep_warm_every_sec() == 240  # "-1" = forever in Ollama; ping anyway


# ---------- Who is speaking ----------

TWO_VOICES = Path(__file__).parent / "audio" / "two_voices.wav"


def test_live_lines_get_speakers_and_audio_is_saved(client, conn):
    session_id = db.create_session(conn)
    audio = load_audio_file(TWO_VOICES)

    with client.websocket_connect(f"/listen/{session_id}") as ws:
        for frame in pcm_frames(TWO_VOICES):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws)

    assert frames[0]["speaker"] == "Speaker 1"
    assert {f["speaker"] for f in frames} == {"Speaker 1", "Speaker 2"}
    saved = [row["speaker"] for row in db.get_lines(conn, session_id)]
    assert saved == [f["speaker"] for f in frames]
    # The audio waits for the speaker check after Stop. It is saved at session
    # time, so it starts a moment after 0 (the time from POST /sessions to here).
    saved_audio = speakers.load_audio(session_id)
    offset = saved_audio.size - audio.size
    assert 0 <= offset < 5 * SAMPLE_RATE  # a busy Mac can be slow here
    assert np.allclose(saved_audio[offset:], audio, atol=0.001)


def test_quick_speaker_names_come_while_someone_talks(client, conn):
    session_id = db.create_session(conn)
    with client.websocket_connect(f"/listen/{session_id}") as ws:
        for frame in pcm_frames(TWO_VOICES):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws, quick_names=True)

    quick = [f for f in frames if f["type"] == "speaker"]
    assert quick, "no quick names were sent"
    assert {f["speaker"] for f in quick} <= {"Speaker 1", "Speaker 2"}
    nemotron = settings.speaker_engine == "nemotron"
    window = speakers.QUICK_SEC if nemotron else api.QUICK_SPEAKER_SEC
    assert all(f["end"] - f["start"] == pytest.approx(window, abs=0.02) for f in quick)
    if not nemotron:
        # Voice prints only match a voice already known: the first name comes after a line.
        first_line = next(i for i, f in enumerate(frames) if f["type"] == "line")
        first_quick = next(i for i, f in enumerate(frames) if f["type"] == "speaker")
        assert first_line < first_quick


def test_speakers_count_is_saved_and_used(client, conn):
    session_id = db.create_session(conn)
    with client.websocket_connect(f"/listen/{session_id}?speakers=1") as ws:
        for frame in pcm_frames(TWO_VOICES):
            ws.send_bytes(frame)
        ws.send_json({"type": "stop"})
        frames = receive_until_closed(ws)

    assert db.get_session(conn, session_id)["max_speakers"] == 1
    assert {f["speaker"] for f in frames} == {
        "Speaker 1"
    }  # two voices, but 1 was asked
