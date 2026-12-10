"""Start the server.

Normal use (launchd runs this):  python -m app.main
  Host and port come from .env. Logs go to LOG_DIR/server.log.
While coding:  uvicorn app.main:app --host 127.0.0.1 --port 8765
  Logs show in the terminal.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import api, db, mcp_server, speakers, stt
from app.config import SERVER_DIR, settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts."""
    try:
        with db.connect(settings.database_url) as conn:
            db.init_db(conn)
    except psycopg.OperationalError as error:
        raise RuntimeError(api.DB_DOWN_MESSAGE) from error
    stt.get_model()  # load the speech-to-text model once, now, not on the first request
    speakers.delete_old_audio()  # kept recordings past AUDIO_KEEP_DAYS
    if settings.speaker_detect:  # the speaker model, also once
        if settings.speaker_engine == "nemotron":
            speakers.get_diarizer()
        else:
            speakers.get_extractor()
    warm_up_models()
    async with mcp_server.server.session_manager.run():  # the /mcp endpoint
        yield


# A 5 s clip of a Mac voice ("Hi John. The deadline is Friday. ..."), used only
# to warm up the models at startup. Silence is not enough: the name-boost tables
# are built while real words are decoded.
WARMUP_WAV = Path(__file__).parent / "warmup.wav"


def warm_up_models() -> None:
    """Run the speech models once on a short clip of real speech.

    Their first run sets things up on the graphics chip and builds the
    name-boost tables, which took 12 s on the first line of a meeting.
    Better now than then.
    """
    try:
        audio = stt.load_audio_file(WARMUP_WAV)
    except stt.AudioError:
        audio = np.zeros(stt.SAMPLE_RATE, dtype=np.float32)
    stt.transcribe_words(audio)
    if settings.speaker_detect and settings.speaker_engine == "nemotron":
        probe = speakers.LiveDiarizer()
        probe.add(0.0, audio)
        probe.finish()


# Build the /mcp endpoint first: this also makes its session manager.
mcp_app = mcp_server.http_app()

app = FastAPI(title="LiEx — Listen and Explain", lifespan=lifespan)
app.include_router(api.router)
# MCP tools for AI apps on this Mac or the tailnet: http://127.0.0.1:8765/mcp
app.router.routes.extend(mcp_app.routes)

# Browser test page (Phase 2): http://127.0.0.1:8765/test/
app.mount(
    "/test", StaticFiles(directory=SERVER_DIR / "web_test", html=True), name="test"
)


# ---------- Run as a service ----------

LOG_MAX_BYTES = 5 * 1024 * 1024  # start a new file at 5 MB
LOG_BACKUPS = 4  # keep server.log + 4 old files = 25 MB at most


def log_config() -> dict[str, Any]:
    """All logs (ours, uvicorn's, the libraries') go to one file that rotates."""
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    handler = {
        "class": "logging.handlers.RotatingFileHandler",
        "filename": str(settings.log_dir / "server.log"),
        "maxBytes": LOG_MAX_BYTES,
        "backupCount": LOG_BACKUPS,
        "encoding": "utf-8",
        "formatter": "plain",
    }
    quiet = {"handlers": ["file"], "level": "INFO", "propagate": False}
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}
        },
        "handlers": {"file": handler},
        "root": {"handlers": ["file"], "level": "INFO"},
        "loggers": {"uvicorn": quiet, "uvicorn.error": quiet, "uvicorn.access": quiet},
    }


if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=log_config())
