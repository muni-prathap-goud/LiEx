"""Tests for speakers.py: live labels, the audio file, and the check after Stop."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import db, speakers
from app.config import settings
from app.stt import SAMPLE_RATE, load_audio_file

AUDIO_DIR = Path(__file__).parent / "audio"
# Two computer voices (A, B) taking turns. The .json says who speaks when.
TWO_VOICES = AUDIO_DIR / "two_voices.wav"
TRUTH = json.loads((AUDIO_DIR / "two_voices.json").read_text())


def vec(*values: float) -> np.ndarray:
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


# ---------- names ----------


@pytest.mark.parametrize(
    ("name", "auto"),
    [("Speaker 1", True), ("Speaker 12", True), ("John", False), (None, False)],
)
def test_is_auto_name(name, auto):
    assert speakers.is_auto_name(name) is auto


# ---------- live tracker ----------


def test_tracker_same_voice_same_speaker_new_voice_new_speaker():
    t = speakers.SpeakerTracker(threshold=0.5)
    assert t.label(vec(1, 0, 0), 3.0) == "Speaker 1"
    assert t.label(vec(0, 1, 0), 3.0) == "Speaker 2"
    assert t.label(vec(0.9, 0.1, 0), 3.0) == "Speaker 1"
    assert t.label(vec(0, 0, 1), 3.0) == "Speaker 3"


def test_tracker_short_line_never_makes_a_new_speaker():
    t = speakers.SpeakerTracker(threshold=0.5)
    t.label(vec(1, 0, 0), 3.0)
    t.label(vec(0, 1, 0), 3.0)
    # Not like anyone, but short ("Okay."): goes to the closest voice.
    assert t.label(vec(0.3, 0.1, 1), 0.6) == "Speaker 1"


def test_tracker_no_voice_print_means_same_as_last_line():
    t = speakers.SpeakerTracker(threshold=0.5)
    assert t.label(None, 0.2) is None
    t.label(vec(1, 0), 3.0)
    t.label(vec(0, 1), 3.0)
    assert t.label(None, 0.2) == "Speaker 2"


def test_tracker_rename_is_used_for_new_lines():
    t = speakers.SpeakerTracker(threshold=0.5)
    t.label(vec(1, 0), 3.0)
    t.rename("Speaker 1", "John")
    assert t.label(vec(1, 0.1), 3.0) == "John"
    assert t.label(vec(0, 1), 3.0) == "Speaker 2"


def test_tracker_is_kept_per_session():
    assert speakers.tracker_for(1) is speakers.tracker_for(1)
    assert speakers.tracker_for(1) is not speakers.tracker_for(2)
    speakers.forget(1)
    assert 1 not in speakers._trackers


# ---------- real voices ----------


def test_real_voices_get_two_speakers_live():
    audio = load_audio_file(TWO_VOICES)
    t = speakers.SpeakerTracker(settings.speaker_threshold)
    labels = [
        t.label(
            speakers.voice_print(speakers.cut(audio, x["start"], x["end"])),
            x["end"] - x["start"],
        )
        for x in TRUTH
    ]
    # A B A A B
    assert labels == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 1", "Speaker 2"]


def test_voice_print_of_too_short_audio_is_none():
    assert speakers.voice_print(np.zeros(100, dtype=np.float32)) is None


# ---------- audio file ----------


def test_audio_file_keeps_session_time_and_is_private(test_audio_dir):
    one_sec = np.full(SAMPLE_RATE, 0.5, dtype=np.float32)
    speakers.save_audio(7, 0.0, one_sec)
    speakers.save_audio(7, 1.0, one_sec * -1)
    # After a reconnect the time jumps: the gap is filled with silence.
    speakers.save_audio(7, 3.0, one_sec)

    audio = speakers.load_audio(7)
    assert audio.size == 4 * SAMPLE_RATE
    assert audio[100] == pytest.approx(0.5, abs=0.001)
    assert audio[SAMPLE_RATE + 100] == pytest.approx(-0.5, abs=0.001)
    assert audio[2 * SAMPLE_RATE + 100] == 0
    assert speakers.audio_path(7).stat().st_mode & 0o777 == 0o600
    assert test_audio_dir.stat().st_mode & 0o777 == 0o700

    speakers.delete_audio(7)
    assert speakers.load_audio(7) is None


# ---------- after Stop ----------


def add_two_voice_session(conn, speaker_names: list[str | None]) -> int:
    """A session with the two-voices lines and its audio file."""
    session_id = db.create_session(conn)
    for x, name in zip(TRUTH, speaker_names, strict=True):
        db.add_line(conn, session_id, x["start"], x["end"], x["text"], name)
    speakers.save_audio(session_id, 0.0, load_audio_file(TWO_VOICES))
    return session_id


def speaker_list(conn, session_id) -> list[str | None]:
    return [row["speaker"] for row in db.get_lines(conn, session_id)]


def test_fix_speakers_corrects_live_mistakes_and_deletes_audio(conn):
    # Live got lines 3 and 5 wrong.
    session_id = add_two_voice_session(
        conn, ["Speaker 1", "Speaker 2", "Speaker 2", "Speaker 1", "Speaker 1"]
    )
    speakers.fix_speakers(conn, session_id)

    assert speaker_list(conn, session_id) == [
        "Speaker 1",
        "Speaker 2",
        "Speaker 1",
        "Speaker 1",
        "Speaker 2",
    ]
    assert speakers.load_audio(session_id) is None


def test_fix_speakers_keeps_typed_names(conn):
    # The user named Speaker 1 "Anna" (lines 1 and 4) and tagged line 5 "Ben" by hand.
    session_id = add_two_voice_session(
        conn, ["Anna", "Speaker 2", "Speaker 2", "Anna", "Ben"]
    )
    speakers.fix_speakers(conn, session_id)

    # Line 3 is Anna's voice: it gets her name. Typed names stay as they are.
    assert speaker_list(conn, session_id) == [
        "Anna",
        "Speaker 1",
        "Anna",
        "Anna",
        "Ben",
    ]


def test_fix_speakers_without_audio_changes_nothing(conn):
    session_id = db.create_session(conn)
    db.add_line(conn, session_id, 0.0, 2.0, "Hello there.", "Speaker 1")
    speakers.fix_speakers(conn, session_id)
    assert speaker_list(conn, session_id) == ["Speaker 1"]


def test_keep_audio_setting_keeps_the_file(conn):
    session_id = add_two_voice_session(conn, [None] * 5)
    object.__setattr__(settings, "keep_audio", True)
    try:
        speakers.fix_speakers(conn, session_id)
    finally:
        object.__setattr__(settings, "keep_audio", False)
    assert speakers.load_audio(session_id) is not None
    assert speaker_list(conn, session_id)[0] == "Speaker 1"


def test_tracker_never_makes_more_than_max_speakers():
    t = speakers.SpeakerTracker(threshold=0.5, max_speakers=2)
    t.label(vec(1, 0, 0), 3.0)
    t.label(vec(0, 1, 0), 3.0)
    # A third voice, but only 2 people: it goes to the closest one.
    assert t.label(vec(0.2, 0.9, 0.4), 3.0) == "Speaker 2"
    assert t.voice_count == 2


def test_tracker_match_knows_voices_but_adds_nobody():
    t = speakers.SpeakerTracker(threshold=0.5)
    assert t.match(vec(1, 0)) is None  # nobody known yet
    t.label(vec(1, 0), 3.0)
    assert t.match(vec(0.95, 0.1)) == "Speaker 1"
    assert t.match(vec(0, 1)) is None
    assert t.voice_count == 1


def test_small_speakers_join_the_closest_voice():
    rows = [
        {"start_sec": 0.0, "end_sec": 5.0},
        {"start_sec": 5.0, "end_sec": 10.0},
        {
            "start_sec": 10.0,
            "end_sec": 11.5,
        },  # 1.5 s only: a voice that sounded different
        {"start_sec": 12.0, "end_sec": 17.0},
    ]
    vectors = [vec(1, 0, 0), vec(0, 1, 0), vec(0.6, 0.3, 0.7), vec(1, 0.1, 0)]
    groups = [0, 1, 2, 0]
    assert speakers._merge_small_groups(rows, vectors, groups) == [0, 1, 0, 0]


def test_fix_speakers_uses_the_saved_speakers_count(conn):
    session_id = add_two_voice_session(conn, [None] * 5)
    db.set_max_speakers(conn, session_id, 1)
    speakers.fix_speakers(conn, session_id)
    assert set(speaker_list(conn, session_id)) == {"Speaker 1"}


# ---------- Nemotron engine: the timeline math (no model needed) ----------


def fake_diarizer(monkeypatch) -> speakers.LiveDiarizer:
    """A LiveDiarizer with the model calls replaced, so we can set the scores by hand."""
    monkeypatch.setattr(
        speakers,
        "get_diarizer",
        lambda: (SimpleNamespace(set_streaming_mode=lambda m: None), None, "cpu"),
    )
    d = speakers.LiveDiarizer()
    return d


def scores(*slots_per_frame: int | None) -> np.ndarray:
    """One frame per entry: the given slot is talking (0.9), the others are quiet."""
    out = np.full((len(slots_per_frame), 8), 0.1, dtype=np.float32)
    for i, slot in enumerate(slots_per_frame):
        if slot is not None:
            out[i, slot] = 0.9
    return out


def test_diarizer_label_is_the_slot_that_talks_most(monkeypatch):
    d = fake_diarizer(monkeypatch)
    d._marks = [(0, 10.0)]  # frame 0 is session second 10
    d._scores = scores(*([0] * 50 + [1] * 50 + [1] * 20 + [None] * 30))  # 1.5 s
    assert d.label(10.0, 10.5) == "Speaker 1"
    assert d.label(10.5, 11.2) == "Speaker 2"
    assert d.label(11.2, 11.5) == "Speaker 2"  # nobody scored: same as the line before
    assert d.label(10.0, 11.2) == "Speaker 2"  # 70 frames of slot 1 vs 50 of slot 0


def test_diarizer_handles_a_time_jump_after_a_reconnect(monkeypatch):
    d = fake_diarizer(monkeypatch)
    d._marks = [(0, 0.0), (100, 60.0)]  # after frame 100 the audio continues at 60 s
    d._scores = scores(*([0] * 100 + [2] * 100))
    assert d.label(0.0, 1.0) == "Speaker 1"
    assert d.label(60.0, 61.0) == "Speaker 3"


def test_diarizer_max_speakers_and_rename(monkeypatch):
    d = fake_diarizer(monkeypatch)
    d.max_speakers = 2
    d._marks = [(0, 0.0)]
    d._scores = scores(*([3] * 40 + [1] * 10))  # slot 3 talks most, but only 2 people
    assert d.label(0.0, 0.5) == "Speaker 2"
    d.rename("Speaker 2", "Anna")
    assert d.label(0.0, 0.5) == "Anna"
    assert d.speaking_now() == (0.0, 0.5, "Anna")


def test_diarizer_speaking_now_is_none_when_quiet(monkeypatch):
    d = fake_diarizer(monkeypatch)
    d._marks = [(0, 0.0)]
    d._scores = scores(*([None] * 50))
    assert d.speaking_now() is None


def test_live_label_is_kept_when_the_after_stop_pass_changes_it(conn):
    session_id = add_two_voice_session(
        conn, ["Speaker 1", "Speaker 2", "Speaker 2", "Speaker 1", "Speaker 1"]
    )
    speakers.fix_speakers(conn, session_id)
    rows = conn.execute(
        "SELECT speaker, speaker_live FROM lines WHERE session_id = %s ORDER BY start_sec",
        (session_id,),
    ).fetchall()
    assert [r["speaker_live"] for r in rows] == [
        "Speaker 1",
        "Speaker 2",
        "Speaker 2",
        "Speaker 1",
        "Speaker 1",
    ]
    assert [r["speaker"] for r in rows] == [
        "Speaker 1",
        "Speaker 2",
        "Speaker 1",
        "Speaker 1",
        "Speaker 2",
    ]


def test_audio_is_kept_for_some_days_then_deleted(conn, test_audio_dir):
    session_id = add_two_voice_session(conn, [None] * 5)
    object.__setattr__(settings, "audio_keep_days", 30)
    try:
        speakers.fix_speakers(conn, session_id)
        assert speakers.load_audio(session_id) is not None  # kept
        # An old recording (40 days) goes; a fresh one stays.
        old = speakers.audio_path(session_id)
        import os
        import time

        os.utime(old, (time.time() - 40 * 86400, time.time() - 40 * 86400))
        fresh = test_audio_dir / "session-123.pcm"
        fresh.write_bytes(b"\x00\x00" * 100)
        assert speakers.delete_old_audio() == 1
        assert not old.exists() and fresh.exists()
    finally:
        object.__setattr__(settings, "audio_keep_days", 0)
