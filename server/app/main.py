"""Start the server.

Run it with:  uvicorn app.main:app --host 127.0.0.1 --port 8765
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import api, db, stt
from app.config import SERVER_DIR, settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts."""
    try:
        with db.connect(settings.database_url) as conn:
            db.init_db(conn)
    except psycopg.OperationalError as error:
        raise RuntimeError(api.DB_DOWN_MESSAGE) from error
    stt.get_model()  # load Whisper once, now, not on the first request
    yield


app = FastAPI(title="Listen and Explain", lifespan=lifespan)
app.include_router(api.router)

# Browser test page (Phase 2): http://127.0.0.1:8765/test/
app.mount(
    "/test", StaticFiles(directory=SERVER_DIR / "web_test", html=True), name="test"
)
