"""Speech to text with faster-whisper. Runs on this Mac only.

The model is loaded once and then reused.
The first load downloads the model file (about 460 MB for small.en).
With WHISPER_OFFLINE=true (the default), we only use the file already on this Mac,
so the server never asks the internet about the model.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio

from app.config import settings
from app.sentence import Sentence, Word, split_words

SAMPLE_RATE = 16000


class AudioError(ValueError):
    """The audio is missing, empty, or in a format we cannot read."""


@lru_cache(maxsize=1)
def get_model() -> WhisperModel:
    """Load Whisper the first time. Return the same model after that."""
    try:
        return WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            local_files_only=settings.whisper_offline,
        )
    except Exception as error:
        if settings.whisper_offline:
            raise RuntimeError(
                f"Whisper model {settings.whisper_model} is not on this Mac yet. "
                "Set WHISPER_OFFLINE=false in server/.env, start the server once "
                "to download it, then set it back to true."
            ) from error
        raise


def load_audio_file(path: str | Path) -> np.ndarray:
    """Read an audio file into 16 kHz mono samples. Raise AudioError if we cannot."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise AudioError("The audio file is missing or empty.")
    try:
        audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    except Exception as error:
        raise AudioError(
            "Could not read this audio. Please send a .wav file."
        ) from error
    if audio.size == 0:
        raise AudioError("The audio file has no sound in it.")
    return audio


# Whisper's own rule for "this part is probably not speech":
# high no-speech score AND low confidence. We drop those parts.
NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0


def build_prompt(context: str | None) -> str | None:
    """The text Whisper sees before the audio: the word list, then the context.

    We put the word list in the prompt text, not in Whisper's "hotwords" option.
    In a test, "hotwords" alone made Whisper skip half of a chunk that started
    in the middle of speech. The prompt text fixed the names just as well.
    """
    parts = []
    if settings.whisper_words.strip():
        parts.append(f"Words: {settings.whisper_words.strip()}.")
    if context and context.strip():
        parts.append(context.strip())
    return " ".join(parts) or None


def transcribe_words(audio: np.ndarray, context: str | None = None) -> list[Word]:
    """Turn 16 kHz mono samples into words with times (in seconds, from the audio start).

    context: the last words said before this audio. It helps Whisper with the
    topic, spelling and punctuation. The word list from .env (WHISPER_WORDS)
    is always sent too.
    """
    segments, _info = get_model().transcribe(
        audio,
        language="en",
        vad_filter=True,
        word_timestamps=True,
        initial_prompt=build_prompt(context),
    )
    words = []
    for segment in segments:
        if (
            segment.no_speech_prob > NO_SPEECH_PROB
            and segment.avg_logprob < LOW_LOGPROB
        ):
            continue
        words += [
            Word(w.word, float(w.start), float(w.end)) for w in segment.words or []
        ]
    return words


def round_times(sentences: list[Sentence]) -> list[Sentence]:
    """Round times to 2 decimals (10 ms). Enough for lines, and easier to read."""
    return [Sentence(s.text, round(s.start, 2), round(s.end, 2)) for s in sentences]


def transcribe_audio(audio: np.ndarray) -> list[Sentence]:
    """Turn 16 kHz mono samples into sentences with times (in seconds)."""
    return round_times(split_words(transcribe_words(audio)))


def transcribe_file(path: str | Path) -> list[Sentence]:
    """Read an audio file and return its sentences with times."""
    return transcribe_audio(load_audio_file(path))
