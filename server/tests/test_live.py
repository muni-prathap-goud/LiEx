"""Tests for app/live.py: cutting a live audio stream into chunks and lines.

We feed test recordings in 0.5 s frames, like the browser and iPhone will.
Whisper and the VAD are real.
"""

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import stt
from app.config import settings
from app.live import (
    LEVEL_TARGET,
    AudioCutter,
    AutoLevel,
    Chunk,
    LiveTranscriber,
    chunk_to_sentences,
    is_made_up,
    should_hold,
)
from app.sentence import Sentence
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
    """Lower case, no commas, no end mark. Whisper is not always the same on these."""
    return text.lower().replace(",", "").rstrip(".?!")


def test_three_sentences_come_out_as_three_lines():
    lines = stream_lines(load_audio_file(THREE_SENTENCES))

    # Three chunks, three lines, and the first word of each line is there.
    # (The exact words differ a little between engines on this computer voice.
    # The raw cutter can cut inside the last word; the live path joins that.)
    assert [plain(s.text).split()[0] for s in lines] == ["hi", "the", "can"]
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


# ---------- Fix 1: hold short lines and join with the next part ----------

PAUSE_IN_SENTENCE = AUDIO_DIR / "pause_in_sentence.wav"
# Made with: say -o pause_in_sentence.wav --file-format=WAVE --data-format=LEI16@16000
#   "It has attendance [[slnc 800]] fees records and transport. [[slnc 900]]
#    Notifications are in one place."


def live_lines(audio: np.ndarray, transcriber: LiveTranscriber | None = None):
    """Send audio + 3 s of silence through LiveTranscriber. Return all lines."""
    t = transcriber or LiveTranscriber()
    audio = np.concatenate([audio, np.zeros(3 * SAMPLE_RATE, dtype=np.float32)])
    lines = []
    for i in range(0, audio.size, FRAME):
        lines += t.add_audio(audio[i : i + FRAME])
    return lines + t.finish()


def test_pause_in_sentence_gives_one_line():
    lines = live_lines(load_audio_file(PAUSE_IN_SENTENCE))

    assert len(lines) == 2
    first = lines[0].text.lower()
    assert "attendance" in first and "transport" in first
    assert "notifications" in lines[1].text.lower()


def test_live_three_sentences_stay_three_lines():
    lines = live_lines(load_audio_file(THREE_SENTENCES))
    texts = [plain(s.text) for s in lines]
    assert len(texts) == 3
    assert texts[0] == "hi john"
    assert texts[1] == "the deadline is friday"
    assert texts[2].startswith("can you send") and texts[2].endswith("report")


def test_live_long_talk_keeps_all_words_once():
    lines = live_lines(load_audio_file(LONG_TALK))
    text = " ".join(s.text for s in lines).lower()
    for word in ("login", "payment", "design", "report", "manager", "quarter"):
        assert text.count(word) == 1, f"'{word}' should appear once in: {text}"


@pytest.mark.parametrize(
    ("text", "start", "end", "hold"),
    [
        ("Hi John.", 0.0, 0.5, True),  # short
        ("It has attendance", 0.0, 1.0, True),  # no end mark
        ("The deadline is Friday.", 0.0, 1.0, False),  # normal line
        ("and then we will keep on talking for a long long time", 0.0, 25.0, False),
    ],
)
def test_should_hold(text, start, end, hold):
    assert should_hold(Sentence(text, start, end)) is hold


# ---------- Fix 2: drop made-up text on noise ----------


@pytest.mark.parametrize(
    ("text", "chunk_sec", "made_up"),
    [
        ("Thanks for watching!", 0.4, True),
        ("you", 0.2, True),
        ("Bye.", 0.5, True),
        ("Bye.", 2.5, False),  # a long chunk: a real "Bye."
        ("Thanks for watching the demo with us.", 0.4, False),  # not the exact phrase
        ("Fees", 0.5, False),
    ],
)
def test_is_made_up(text, chunk_sec, made_up):
    assert is_made_up([Sentence(text, 0.0, chunk_sec)], chunk_sec) is made_up


def test_short_click_is_not_speech():
    # 3 s of silence with one 0.1 s burst of noise in the middle
    rng = np.random.default_rng(0)
    audio = np.zeros(3 * SAMPLE_RATE, dtype=np.float32)
    audio[SAMPLE_RATE : SAMPLE_RATE + 1600] = rng.uniform(-0.5, 0.5, 1600)
    assert stream(audio) == []


def test_segments_marked_not_speech_are_dropped(monkeypatch):
    class Seg:
        def __init__(self, text, no_speech_prob, avg_logprob):
            self.no_speech_prob = no_speech_prob
            self.avg_logprob = avg_logprob
            self.words = [SimpleNamespace(word=text, start=0.0, end=0.5)]

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            segs = [Seg("real", 0.1, -0.3), Seg("noise", 0.9, -1.5)]
            return segs, None

    monkeypatch.setattr(stt, "settings", replace(settings, stt_engine="whisper"))
    monkeypatch.setattr(stt, "get_whisper", lambda: FakeModel())
    words = stt.transcribe_words(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert [w.text for w in words] == ["real"]


# ---------- Fix 3A and 3B: context and word list go to Whisper ----------


def test_whisper_gets_context_and_word_list(monkeypatch):
    seen = {}

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            seen.update(kwargs)
            return [], None

    monkeypatch.setattr(stt, "get_whisper", lambda: FakeModel())
    monkeypatch.setattr(
        stt,
        "settings",
        replace(settings, stt_engine="whisper", whisper_words="Priya, GTM"),
    )

    stt.transcribe_words(
        np.zeros(SAMPLE_RATE, dtype=np.float32), "We talked about fees."
    )

    # The word list goes inside the prompt text, not in "hotwords" (see build_prompt).
    assert seen["initial_prompt"] == "Words: Priya, GTM. We talked about fees."
    assert "hotwords" not in seen


@pytest.mark.parametrize(
    ("words", "context", "prompt"),
    [
        ("", None, None),
        ("", "Hi.", "Hi."),
        ("Priya", None, "Words: Priya."),
        ("  ", "  ", None),
    ],
)
def test_build_prompt(monkeypatch, words, context, prompt):
    monkeypatch.setattr(stt, "settings", replace(settings, whisper_words=words))
    assert stt.build_prompt(context) == prompt


def test_word_list_does_not_lose_words(monkeypatch):
    # With Whisper's "hotwords" option, this chunk lost half its words.
    monkeypatch.setattr(
        stt, "settings", replace(settings, whisper_words="Muniprathap, Priya, GTM, MCP")
    )
    for lines in (
        stream_lines(load_audio_file(LONG_TALK)),
        live_lines(load_audio_file(LONG_TALK)),
    ):
        text = " ".join(s.text for s in lines).lower()
        for word in ("login", "payment", "report", "manager", "month", "quarter"):
            assert word in text, f"'{word}' is missing in: {text}"


def test_live_transcriber_passes_recent_lines_as_context(monkeypatch):
    contexts = []

    def fake_words(audio, context=None):
        contexts.append(context)
        return [stt.Word(" Okay, next point.", 0.1, 0.6)]

    monkeypatch.setattr(stt, "transcribe_words", fake_words)
    t = LiveTranscriber(context="The budget is ready.")
    live_lines(load_audio_file(THREE_SENTENCES), t)

    assert contexts[0] == "The budget is ready."
    # Later chunks also get the lines that came before them
    assert "Okay, next point." in contexts[-1]


# ---------- Hurry: cut sooner while a line is held ----------


def test_hurry_cuts_the_next_chunk_sooner():
    audio = load_audio_file(LONG_TALK)
    normal = AudioCutter()
    hurried = AudioCutter()
    hurried.hurry(2.5)
    first_normal = next(
        c for i in range(0, audio.size, FRAME) for c in normal.add(audio[i : i + FRAME])
    )
    first_hurried = next(
        c
        for i in range(0, audio.size, FRAME)
        for c in hurried.add(audio[i : i + FRAME])
    )
    assert real_length(first_hurried) < real_length(first_normal)
    assert real_length(first_hurried) <= 2.5 + 0.6  # the look-back and a little slack
    hurried.hurry(None)
    assert hurried._chunk_limit == normal._chunk_limit


# ---------- Auto level: quiet sound is made louder before the speech detector ----------


def test_normal_sound_is_not_changed():
    level = AutoLevel(max_gain=30.0)
    frame = np.full(FRAME, 0.5, dtype=np.float32)
    out = level.apply(frame)
    assert level.gain == 1.0
    assert np.array_equal(out, frame)


def test_quiet_sound_is_made_louder_up_to_the_target():
    level = AutoLevel(max_gain=30.0)
    frame = np.full(FRAME, 0.05, dtype=np.float32)
    out = level.apply(frame)
    assert abs(float(out.max()) - LEVEL_TARGET) < 1e-5
    assert abs(level.gain - LEVEL_TARGET / 0.05) < 1e-5


def test_gain_never_goes_over_the_limit():
    level = AutoLevel(max_gain=30.0)
    out = level.apply(np.full(FRAME, 0.001, dtype=np.float32))
    assert level.gain == 30.0
    assert abs(float(out.max()) - 0.03) < 1e-5


def test_a_loud_word_keeps_the_gain_low_for_a_while():
    level = AutoLevel(max_gain=30.0)
    level.apply(np.full(FRAME, 0.6, dtype=np.float32))
    level.apply(np.full(FRAME, 0.01, dtype=np.float32))  # a quiet frame right after
    assert level.gain < 1.1  # the remembered peak is still high


def test_auto_level_off():
    level = AutoLevel(max_gain=0.0)
    frame = np.full(FRAME, 0.01, dtype=np.float32)
    assert np.array_equal(level.apply(frame), frame)


def test_quiet_recording_still_gives_all_lines():
    # The same recording at 1/60 of its level, like a phone far from the people.
    lines = live_lines(load_audio_file(THREE_SENTENCES) / 60.0)
    texts = [plain(s.text) for s in lines]
    assert len(texts) == 3
    assert texts[1] == "the deadline is friday"
