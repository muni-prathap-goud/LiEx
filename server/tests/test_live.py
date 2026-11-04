"""Tests for app/live.py: cutting a live audio stream into chunks and lines.

We feed test recordings in 0.5 s frames, like the browser and iPhone will.
Whisper and the VAD are real.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np

from app.config import settings
from app.live import AudioCutter, Chunk, chunk_to_sentences
from app.stt import SAMPLE_RATE, load_audio_file

AUDIO_DIR = Path(__file__).parent / "audio"
FRAME = SAMPLE_RATE // 2  # 0.5 s

# Made with: say -r 175 -o long_talk.wav --file-format=WAVE --data-format=LEI16@16000
#   "Today we need to finish the new login page and fix the bugs in the payment flow
#    and update the user guide and talk to the design team about the new colors and
#    then send the final report to the manager before the end of the month so that
#    everyone on the team knows the plan for the next quarter"
# About 14.5 s with no 300 ms pause, so the 10 s cut must happen.
LONG_TALK = AUDIO_DIR / "long_talk.wav"
THREE_SENTENCES = AUDIO_DIR / "three_sentences.wav"


def stream(audio: np.ndarray, start_sec: float = 0.0) -> list[Chunk]:
    """Send audio in 0.5 s frames, then flush. Return all chunks."""
    cutter = AudioCutter(start_sec)
    chunks = []
    for i in range(0, audio.size, FRAME):
        chunks += cutter.add(audio[i : i + FRAME])
    return chunks + cutter.flush()


def stream_lines(audio: np.ndarray, start_sec: float = 0.0):
    return [s for chunk in stream(audio, start_sec) for s in chunk_to_sentences(chunk)]


def real_length(chunk: Chunk) -> float:
    """Length of the chunk without its look-back part."""
    return chunk.start_sec + chunk.audio.size / SAMPLE_RATE - chunk.keep_from_sec


def plain(text: str) -> str:
    """Lower case, no end mark. Whisper sometimes skips the dot on a short chunk."""
    return text.lower().rstrip(".?!")


def test_three_sentences_come_out_as_three_lines():
    lines = stream_lines(load_audio_file(THREE_SENTENCES))

    # Every word must be there, including the first word of each line.
    assert [plain(s.text) for s in lines] == [
        "hi john",
        "the deadline is friday",
        "can you send the report",
    ]
    # Times are close to the times from the whole-file test (stt): 0.0, 1.58, 3.68
    for line, expected_start in zip(lines, [0.0, 1.58, 3.68], strict=True):
        assert abs(line.start - expected_start) < 0.4


def test_times_are_session_times():
    lines = stream_lines(load_audio_file(THREE_SENTENCES), start_sec=100.0)
    assert 99.5 < lines[0].start < 100.5
    assert lines[-1].end < 106.0


def test_silence_gives_no_chunks_and_buffer_stays_small():
    cutter = AudioCutter()
    silence = np.zeros(FRAME, dtype=np.float32)
    for _ in range(20):  # 10 s of silence
        assert cutter.add(silence) == []
    assert cutter.buffered_sec <= settings.lookback_sec + 0.5
    assert cutter.flush() == []


def test_long_talk_is_cut_at_max_chunk():
    chunks = stream(load_audio_file(LONG_TALK))

    assert len(chunks) >= 2
    for chunk in chunks:
        assert real_length(chunk) <= settings.max_chunk_sec + 0.01


def test_long_talk_keeps_all_words_once():
    lines = stream_lines(load_audio_file(LONG_TALK))
    text = " ".join(s.text for s in lines).lower()

    for word in ("login", "payment", "design", "report", "manager", "quarter"):
        assert text.count(word) == 1, f"'{word}' should appear once in: {text}"


def test_lines_do_not_overlap_in_time():
    lines = stream_lines(load_audio_file(LONG_TALK))
    for before, after in pairwise(lines):
        assert before.end <= after.start + 0.05
