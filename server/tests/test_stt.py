"""Tests for app/stt.py. These run the real Whisper model, so they take a few seconds."""

from itertools import pairwise
from pathlib import Path

import pytest

from app.stt import AudioError, transcribe_file

AUDIO_DIR = Path(__file__).parent / "audio"

# Made with: say -o three_sentences.wav --file-format=WAVE --data-format=LEI16@16000
#   "Hi John. [[slnc 700]] The deadline is Friday. [[slnc 700]] Can you send the report?"
# [[slnc 700]] adds a 0.7 s pause. Without pauses, Whisper writes one sentence with commas.
THREE_SENTENCES = AUDIO_DIR / "three_sentences.wav"


def test_transcribe_gives_three_sentences():
    sentences = transcribe_file(THREE_SENTENCES)

    assert len(sentences) == 3
    texts = [s.text.lower() for s in sentences]
    assert "john" in texts[0]
    assert "deadline" in texts[1] and "friday" in texts[1]
    assert "report" in texts[2] and texts[2].endswith("?")


def test_transcribe_times_are_in_order():
    sentences = transcribe_file(THREE_SENTENCES)

    for s in sentences:
        assert type(s.start) is float and type(s.end) is float
        assert 0 <= s.start < s.end
    for before, after in pairwise(sentences):
        assert before.end <= after.start
    assert sentences[-1].end <= 5.5  # the file is about 5.2 seconds long


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(AudioError, match="missing or empty"):
        transcribe_file(tmp_path / "nothing.wav")


def test_empty_file_gives_clear_error(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioError, match="missing or empty"):
        transcribe_file(empty)


def test_not_audio_gives_clear_error(tmp_path):
    fake = tmp_path / "fake.wav"
    fake.write_text("this is not audio")
    with pytest.raises(AudioError, match="Could not read"):
        transcribe_file(fake)


def test_offline_mode_gives_clear_message_for_missing_model(monkeypatch):
    from dataclasses import replace

    from app import stt

    monkeypatch.setattr(
        stt,
        "settings",
        replace(stt.settings, whisper_model="no-such-model-xyz", whisper_offline=True),
    )
    stt.get_model.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="is not on this Mac yet"):
            stt.get_model()
    finally:
        stt.get_model.cache_clear()
