"""Settings for the app. Values come from server/.env.

If a value is missing in .env, the default below is used.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# The project folder: listen-and-explain/
ROOT_DIR = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT_DIR / "server"

load_dotenv(SERVER_DIR / ".env")


def _get_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _get_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _get_path(name: str, default: Path) -> Path:
    """A relative path is read from the server/ folder, wherever the server starts."""
    path = Path(os.getenv(name, str(default))).expanduser()
    return path if path.is_absolute() else (SERVER_DIR / path).resolve()


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    return value in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    database_url: str
    test_database_url: str
    stt_engine: str
    parakeet_model: str
    stt_beam: int
    stt_boost: float
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_words: str
    word_fixes: str
    whisper_offline: bool
    llm_provider: str
    anthropic_api_key: str = field(repr=False)  # secret: never printed
    claude_explain_model: str
    claude_summary_model: str
    claude_timeout_sec: float
    ollama_url: str
    ollama_model: str
    ollama_timeout_sec: float
    ollama_keep_alive: str
    explain_context_lines: int
    explain_more_context_lines: int
    summary_chunk_words: int
    words_max: int
    mcp_allowed_hosts: str
    log_dir: Path
    vad_min_silence_ms: int
    vad_min_speech_ms: int
    max_chunk_sec: float
    lookback_sec: float
    line_join_wait_sec: float
    auto_level_max_gain: float
    speaker_detect: bool
    speaker_engine: str
    nemotron_model: str
    speaker_latency: str
    speaker_model: Path
    speaker_threshold: float
    audio_dir: Path
    keep_audio: bool
    audio_keep_days: int
    debug_log_text: bool


def load_settings() -> Settings:
    settings = Settings(
        host=_get_str("HOST", "127.0.0.1"),
        port=_get_int("PORT", 8765),
        database_url=_get_str(
            "DATABASE_URL", "postgresql://listen@127.0.0.1:5432/listen"
        ),
        test_database_url=_get_str(
            "TEST_DATABASE_URL", "postgresql://listen@127.0.0.1:5432/listen_test"
        ),
        stt_engine=_get_str("STT_ENGINE", "parakeet").strip().lower(),
        parakeet_model=_get_str("PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v2"),
        stt_beam=_get_int("STT_BEAM", 4),
        stt_boost=_get_float("STT_BOOST", 3.0),
        whisper_model=_get_str("WHISPER_MODEL", "small.en"),
        whisper_device=_get_str("WHISPER_DEVICE", "cpu"),
        whisper_compute_type=_get_str("WHISPER_COMPUTE_TYPE", "int8"),
        whisper_words=_get_str("WHISPER_WORDS", ""),
        word_fixes=_get_str("WORD_FIXES", ""),
        whisper_offline=_get_bool("WHISPER_OFFLINE", True),
        llm_provider=_get_str("LLM_PROVIDER", "ollama").strip().lower(),
        anthropic_api_key=_get_str("ANTHROPIC_API_KEY", "").strip(),
        claude_explain_model=_get_str("CLAUDE_EXPLAIN_MODEL", "claude-haiku-5-5"),
        claude_summary_model=_get_str("CLAUDE_SUMMARY_MODEL", "claude-opus-5-5"),
        claude_timeout_sec=_get_float("CLAUDE_TIMEOUT_SEC", 120.0),
        ollama_url=_get_str("OLLAMA_URL", "http://127.0.0.1:11434"),
        ollama_model=_get_str("OLLAMA_MODEL", "llama3.1:8b"),
        ollama_timeout_sec=_get_float("OLLAMA_TIMEOUT_SEC", 120.0),
        ollama_keep_alive=_get_str("OLLAMA_KEEP_ALIVE", "5m"),
        explain_context_lines=_get_int("EXPLAIN_CONTEXT_LINES", 3),
        explain_more_context_lines=_get_int("EXPLAIN_MORE_CONTEXT_LINES", 15),
        summary_chunk_words=_get_int("SUMMARY_CHUNK_WORDS", 1500),
        words_max=_get_int("WORDS_MAX", 15),
        mcp_allowed_hosts=_get_str("MCP_ALLOWED_HOSTS", ""),
        log_dir=Path(
            _get_str("LOG_DIR", str(Path.home() / "Library" / "Logs" / "ListenExplain"))
        ).expanduser(),
        vad_min_silence_ms=_get_int("VAD_MIN_SILENCE_MS", 300),
        vad_min_speech_ms=_get_int("VAD_MIN_SPEECH_MS", 250),
        max_chunk_sec=_get_float("MAX_CHUNK_SEC", 10.0),
        lookback_sec=_get_float("LOOKBACK_SEC", 0.5),
        line_join_wait_sec=_get_float("LINE_JOIN_WAIT_SEC", 2.0),
        auto_level_max_gain=_get_float("AUTO_LEVEL_MAX_GAIN", 30.0),
        speaker_detect=_get_bool("SPEAKER_DETECT", True),
        speaker_engine=_get_str("SPEAKER_ENGINE", "nemotron").strip().lower(),
        nemotron_model=_get_str("NEMOTRON_MODEL", "nvidia/Nemotron-3-Diarization"),
        speaker_latency=_get_str("SPEAKER_LATENCY", "very_low_latency").strip(),
        speaker_model=_get_path(
            "SPEAKER_MODEL",
            SERVER_DIR / "models" / "nemo_en_titanet_small.onnx",
        ),
        speaker_threshold=_get_float("SPEAKER_THRESHOLD", 0.4),
        audio_dir=_get_path("AUDIO_DIR", ROOT_DIR / "data" / "audio"),
        keep_audio=_get_bool("KEEP_AUDIO", False),
        audio_keep_days=_get_int("AUDIO_KEEP_DAYS", 0),
        debug_log_text=_get_bool("DEBUG_LOG_TEXT", False),
    )
    if settings.llm_provider not in ("ollama", "claude"):
        raise ValueError("LLM_PROVIDER must be ollama or claude.")
    if settings.speaker_engine not in ("nemotron", "embeddings"):
        raise ValueError("SPEAKER_ENGINE must be nemotron or embeddings.")
    if settings.stt_engine not in ("parakeet", "whisper"):
        raise ValueError("STT_ENGINE must be parakeet or whisper.")
    if settings.host == "0.0.0.0":
        raise ValueError("HOST must not be 0.0.0.0. Use 127.0.0.1.")
    if settings.database_url == settings.test_database_url:
        raise ValueError("TEST_DATABASE_URL must be different from DATABASE_URL.")
    return settings


settings = load_settings()

# Offline mode for the model files (Parakeet, Nemotron, Whisper). This must be set
# here, before any Hugging Face library is loaded: the library reads it only once,
# when it loads. Set later (as before), the server still asked the internet about
# the models at every start ("unauthenticated requests to the HF Hub" in the log).
if settings.whisper_offline:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
