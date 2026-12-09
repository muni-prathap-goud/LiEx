"""Speech to text. Runs on this Mac only.

Two engines, picked with STT_ENGINE in .env:
- parakeet (default): NVIDIA Parakeet TDT 0.6B on the Mac's graphics chip (MLX).
  Fast (about 0.2 s per chunk). Names from WHISPER_WORDS are boosted in the
  beam search, so the model prefers them.
- whisper: faster-whisper small.en on the CPU (about 1.5 s per chunk). The
  older engine, kept as a fallback.

Each model is loaded once and then reused. The first load downloads the model
file (about 460 MB for small.en, 1.2 GB for Parakeet).
With WHISPER_OFFLINE=true (the default), we only use the files already on this
Mac, so the server never asks the internet about the models.
"""

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel, decode_audio

from app.config import settings
from app.sentence import Sentence, Word, split_words

SAMPLE_RATE = 16000


class AudioError(ValueError):
    """The audio is missing, empty, or in a format we cannot read."""


def engine_name() -> str:
    """For /health and logs: "parakeet (mlx-community/...)" or "whisper (small.en)"."""
    if settings.stt_engine == "parakeet":
        return f"parakeet ({settings.parakeet_model})"
    return f"whisper ({settings.whisper_model})"


def get_model():
    """Load the chosen engine the first time. Return the same model after that."""
    if settings.stt_engine == "parakeet":
        return get_parakeet()
    return get_whisper()


@lru_cache(maxsize=1)
def get_whisper() -> WhisperModel:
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


# MLX (the library Parakeet runs on) keeps its work queues per thread. Using the
# model from another thread than the one that loaded it fails with "There is no
# Stream in current thread". So one thread owns Parakeet: it loads it and runs it.
_parakeet_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet")


def _on_parakeet_thread(function, *args):
    """Run `function` on the Parakeet thread and wait for the result."""
    if threading.current_thread().name.startswith("parakeet"):
        return function(*args)  # already there (never wait on our own thread)
    return _parakeet_thread.submit(function, *args).result()


def get_parakeet():
    """Load Parakeet the first time. Return the same model after that."""
    return _on_parakeet_thread(_load_parakeet)


@lru_cache(maxsize=1)
def _load_parakeet():
    from parakeet_mlx import from_pretrained

    if settings.whisper_offline:
        # Only the model files already on this Mac. Never ask the internet.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return from_pretrained(settings.parakeet_model)
    except Exception as error:
        if settings.whisper_offline:
            raise RuntimeError(
                f"Parakeet model {settings.parakeet_model} is not on this Mac yet. "
                "Set WHISPER_OFFLINE=false in server/.env, start the server once "
                "to download it, then set it back to true."
            ) from error
        raise


def word_list() -> list[str]:
    """Names and work words from .env (WHISPER_WORDS), one per item."""
    return [w.strip() for w in settings.whisper_words.split(",") if w.strip()]


@lru_cache(maxsize=1)
def _parakeet_decoding():
    """How Parakeet picks words: beam search with the word list boosted.

    Boost 3.0 was the best in a test. 5.0 and more made the model force the
    names into the wrong places and the text fell apart.
    """
    from parakeet_mlx import Beam, DecodingConfig, boost

    words = word_list()
    if settings.stt_beam <= 1 or not words:
        return DecodingConfig()
    machine = boost.words({w: settings.stt_boost for w in words})
    booster = boost.lift(machine, get_parakeet().vocabulary)
    return DecodingConfig(decoding=Beam(beam_size=settings.stt_beam, booster=booster))


def _parakeet_words(audio: np.ndarray) -> list[Word]:
    """Parakeet: audio -> words with times. Its context prompt is not used (none)."""
    return _on_parakeet_thread(_parakeet_run, audio)


def _parakeet_run(audio: np.ndarray) -> list[Word]:
    """The real work. Always on the Parakeet thread, one chunk at a time."""
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    model = _load_parakeet()
    if audio.size < model.preprocessor_config.hop_length:
        return []
    mel = get_logmel(mx.array(audio.astype(np.float32)), model.preprocessor_config)
    result = model.generate(mel, decoding_config=_parakeet_decoding())[0]
    return tokens_to_words(
        [(t.text, float(t.start), float(t.end)) for t in result.tokens]
    )


def tokens_to_words(tokens: list[tuple[str, float, float]]) -> list[Word]:
    """Join word pieces into words. A piece that starts with a space starts a word.

    Parakeet writes "Friday." as " F", "r", "id", "ay", ".". Some words start with
    a bare " " piece instead (" ", "ve", "nd", "or" = "vendor"). The word gets the
    start of its first piece and the end of its last piece.
    """
    words: list[Word] = []
    new_word = True
    for text, start, end in tokens:
        if not text.strip():
            new_word = True  # a bare " " piece: the next piece starts a word
            continue
        if words and not new_word and not text.startswith(" "):
            last = words[-1]
            words[-1] = Word(last.text + text, last.start, max(last.end, end))
        else:
            words.append(Word(" " + text.lstrip(), start, end))
        new_word = False
    return words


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

    context: the last words said before this audio. Whisper uses it for the
    topic, spelling and punctuation; Parakeet has no such input and ignores it.
    The word list from .env (WHISPER_WORDS) is used by both engines.
    """
    if settings.stt_engine == "parakeet":
        return _parakeet_words(audio)
    segments, _info = get_whisper().transcribe(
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


# ---------- Fix known spelling mistakes ----------
# The speech model makes the same mistakes again and again ("Pria" for "Priya").
# WORD_FIXES in .env lists them: "Pria=Priya, Ack me=Acme".
# A fix matches whole words only, in any case: "pria." -> "Priya.", "Vedas" stays.


def parse_word_fixes(text: str) -> list[tuple[str, str]]:
    """ "Pria=Priya, Ack me=Acme" -> [("Pria", "Priya"), ("Ack me", "Acme")].

    Items without "=" or with an empty side are skipped.
    """
    fixes = []
    for item in text.split(","):
        wrong, sep, right = item.partition("=")
        wrong, right = " ".join(wrong.split()), right.strip()
        if sep and wrong and right:
            fixes.append((wrong, right))
    return fixes


def _fix_pattern(wrong: str) -> re.Pattern:
    """Whole words only. Any space between the words of a phrase counts."""
    words = r"\s+".join(re.escape(w) for w in wrong.split())
    return re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)


def fix_words(text: str, fixes: list[tuple[str, str]] | None = None) -> str:
    """Correct the known mistakes in one line of text (from WORD_FIXES)."""
    if fixes is None:
        fixes = parse_word_fixes(settings.word_fixes)
    for wrong, right in fixes:
        text = _fix_pattern(wrong).sub(lambda _, right=right: right, text)
    return text


def clean_sentences(sentences: list[Sentence]) -> list[Sentence]:
    """The last step for every new line: round the times and fix known mistakes."""
    fixes = parse_word_fixes(settings.word_fixes)
    return [
        Sentence(fix_words(s.text, fixes), s.start, s.end)
        for s in round_times(sentences)
    ]


def transcribe_audio(audio: np.ndarray) -> list[Sentence]:
    """Turn 16 kHz mono samples into sentences with times (in seconds)."""
    return clean_sentences(split_words(transcribe_words(audio)))


def transcribe_file(path: str | Path) -> list[Sentence]:
    """Read an audio file and return its sentences with times."""
    return transcribe_audio(load_audio_file(path))
