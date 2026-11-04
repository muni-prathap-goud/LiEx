"""Speech to text with faster-whisper. Runs on this Mac only.

The model is loaded once and then reused.
The first load downloads the model file (about 460 MB for small.en). After that it works offline.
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
    return WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )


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


def transcribe_words(audio: np.ndarray) -> list[Word]:
    """Turn 16 kHz mono samples into words with times (in seconds, from the audio start)."""
    segments, _info = get_model().transcribe(
        audio,
        language="en",
        vad_filter=True,
        word_timestamps=True,
    )
    return [
        Word(text=w.word, start=float(w.start), end=float(w.end))
        for segment in segments
        for w in (segment.words or [])
    ]


def round_times(sentences: list[Sentence]) -> list[Sentence]:
    """Round times to 2 decimals (10 ms). Enough for lines, and easier to read."""
    return [Sentence(s.text, round(s.start, 2), round(s.end, 2)) for s in sentences]


def transcribe_audio(audio: np.ndarray) -> list[Sentence]:
    """Turn 16 kHz mono samples into sentences with times (in seconds)."""
    return round_times(split_words(transcribe_words(audio)))


def transcribe_file(path: str | Path) -> list[Sentence]:
    """Read an audio file and return its sentences with times."""
    return transcribe_audio(load_audio_file(path))
