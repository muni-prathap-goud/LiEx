"""Who is speaking: voice prints, speaker labels, and the meeting audio file.

Live: each new line gets a voice print. It is compared with the voices heard so
far in this session. Close enough -> the same "Speaker N". Else a new speaker.

After Stop: all lines are labeled again in two passes with the saved audio
(more accurate), and the audio file is deleted.

Names the user typed (like "John") are never changed by this code.
"""

import re
import threading
from pathlib import Path

import numpy as np
import psycopg
import sherpa_onnx

from app import db, stt
from app.config import settings

SAMPLE_RATE = stt.SAMPLE_RATE
# Below this, the audio is too short for any voice print.
MIN_PRINT_SEC = 0.3
# A line shorter than this ("Okay.") gives a weak voice print.
# It never makes a new speaker. It goes to the closest known voice.
SHORT_LINE_SEC = 1.0

_AUTO_NAME = re.compile(r"^Speaker \d+$")


def auto_name(number: int) -> str:
    return f"Speaker {number}"


def is_auto_name(name: str | None) -> bool:
    """True for names this code made ("Speaker 2"). False for names the user typed."""
    return name is not None and bool(_AUTO_NAME.match(name))


# ---------- Voice prints ----------

_extractor: sherpa_onnx.SpeakerEmbeddingExtractor | None = None
_extractor_lock = threading.Lock()


def get_extractor() -> sherpa_onnx.SpeakerEmbeddingExtractor:
    """Load the voice model once. Called at startup, like Whisper."""
    global _extractor
    with _extractor_lock:
        if _extractor is None:
            path = settings.speaker_model
            if not path.is_file():
                raise RuntimeError(
                    f"Voice model not found: {path}. Download it (see README), "
                    "or set SPEAKER_DETECT=false in .env."
                )
            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path), num_threads=2
            )
            _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        return _extractor


def voice_print(audio: np.ndarray) -> np.ndarray | None:
    """A voice print of this audio, length 1. None if the audio is too short."""
    if audio.size < MIN_PRINT_SEC * SAMPLE_RATE:
        return None
    extractor = get_extractor()
    stream = extractor.create_stream()
    stream.accept_waveform(SAMPLE_RATE, audio.astype(np.float32))
    stream.input_finished()
    vector = np.array(extractor.compute(stream), dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else None


# ---------- Live labels ----------


class SpeakerTracker:
    """The voices heard so far in one session. Gives each new line a label."""

    def __init__(self, threshold: float, max_speakers: int | None = None) -> None:
        self.threshold = threshold
        self.max_speakers = (
            max_speakers  # never more people than this (None = no limit)
        )
        self._names: list[str] = []
        self._sums: list[np.ndarray] = []  # sum of the voice prints of each speaker
        self._last: str | None = None

    def label(self, vector: np.ndarray | None, duration_sec: float) -> str | None:
        """The speaker for one line, from its voice print."""
        if vector is None:
            return self._last  # no voice print: most likely the same person
        best, score = self._closest(vector)
        is_short = duration_sec < SHORT_LINE_SEC
        full = self.max_speakers is not None and len(self._names) >= self.max_speakers
        if best is None or (score < self.threshold and not is_short and not full):
            self._names.append(auto_name(len(self._names) + 1))
            self._sums.append(np.zeros_like(vector))
            best = len(self._names) - 1
        if not is_short:  # weak voice prints would blur the speaker's voice
            self._sums[best] += vector
        elif not self._sums[best].any():
            self._sums[best] += vector  # nothing better yet
        self._last = self._names[best]
        return self._last

    def match(self, vector: np.ndarray | None) -> str | None:
        """A known voice that sounds like this, or None. Learns nothing, adds nobody.

        For the quick name while someone is still talking: a short piece of audio
        is too weak to say "this is a new person".
        """
        if vector is None:
            return None
        best, score = self._closest(vector)
        return (
            self._names[best] if best is not None and score >= self.threshold else None
        )

    @property
    def voice_count(self) -> int:
        return len(self._sums)

    def closest(self, vector: np.ndarray) -> int | None:
        """The number of the known voice closest to this voice print."""
        return self._closest(vector)[0]

    def rename(self, old: str, new: str) -> None:
        self._names = [new if name == old else name for name in self._names]
        if self._last == old:
            self._last = new

    def _closest(self, vector: np.ndarray) -> tuple[int | None, float]:
        if not self._sums:
            return None, 0.0
        scores = [float(s @ vector / (np.linalg.norm(s) or 1.0)) for s in self._sums]
        best = int(np.argmax(scores))
        return best, scores[best]


# One tracker per open session. Kept in memory, so a reconnect keeps the voices.
_trackers: dict[int, SpeakerTracker] = {}
_trackers_lock = threading.Lock()


def tracker_for(session_id: int, max_speakers: int | None = None) -> SpeakerTracker:
    with _trackers_lock:
        if session_id not in _trackers:
            _trackers[session_id] = SpeakerTracker(settings.speaker_threshold)
        tracker = _trackers[session_id]
        if max_speakers is not None:
            tracker.max_speakers = max_speakers
        return tracker


def rename_live(session_id: int, old: str, new: str) -> None:
    """Use the new name for new lines too, if the session is still listening."""
    with _trackers_lock:
        tracker = _trackers.get(session_id)
    if tracker is not None:
        tracker.rename(old, new)


def forget(session_id: int) -> None:
    with _trackers_lock:
        _trackers.pop(session_id, None)


# ---------- The meeting audio file ----------
# Raw 16-bit PCM. Byte position = session time, so a reconnect writes in the
# right place. Only this Mac user can read the folder.


def audio_path(session_id: int) -> Path:
    return settings.audio_dir / f"session-{session_id}.pcm"


def save_audio(session_id: int, start_sec: float, samples: np.ndarray) -> None:
    """Write audio at its place in the session (start_sec = session time)."""
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    settings.audio_dir.chmod(0o700)
    path = audio_path(session_id)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    with open(path, "r+b" if path.exists() else "wb") as f:
        f.seek(round(start_sec * SAMPLE_RATE) * 2)
        f.write(pcm)
    path.chmod(0o600)


def load_audio(session_id: int) -> np.ndarray | None:
    path = audio_path(session_id)
    if not path.exists():
        return None
    data = np.frombuffer(path.read_bytes(), dtype="<i2")
    return data.astype(np.float32) / 32768.0


def delete_audio(session_id: int) -> None:
    audio_path(session_id).unlink(missing_ok=True)


def cut(audio: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    return audio[int(start_sec * SAMPLE_RATE) : int(end_sec * SAMPLE_RATE)]


# ---------- After Stop: check all lines again ----------


def fix_speakers(conn: psycopg.Connection, session_id: int) -> None:
    """Label all lines again, using the whole meeting audio. Then delete the audio.

    Lines with a name the user typed keep it. If most lines of one voice have
    the same typed name, the other lines of that voice get it too.
    """
    audio = load_audio(session_id)
    if audio is None:
        forget(session_id)
        return
    rows = db.get_lines(conn, session_id)
    if rows:
        session = db.get_session(conn, session_id)
        labels = _labels_for(rows, audio, session["max_speakers"] if session else None)
        changes = [
            (row["id"], name)
            for row, name in zip(rows, labels, strict=True)
            if not row["speaker"] or is_auto_name(row["speaker"])
            if name != row["speaker"]
        ]
        db.set_speakers(conn, changes)
    if not settings.keep_audio:
        delete_audio(session_id)
    forget(session_id)


def _labels_for(
    rows: list[dict], audio: np.ndarray, max_speakers: int | None = None
) -> list[str | None]:
    """Two passes over the whole meeting.

    1. The same steps as live: learn each person's voice from all their lines.
    2. Give every line to the closest of these final voices. This fixes early
       lines, from the time we had heard only a little of each person.
    (A test on a real meeting: a clustering library split one person into many
    groups. These two passes did not.)
    """
    vectors = [voice_print(cut(audio, r["start_sec"], r["end_sec"])) for r in rows]
    tracker = SpeakerTracker(settings.speaker_threshold, max_speakers)
    for r, v in zip(rows, vectors, strict=True):
        tracker.label(v, r["end_sec"] - r["start_sec"])
    if not tracker.voice_count:
        return [row["speaker"] for row in rows]  # too little audio to say more

    groups = [tracker.closest(v) if v is not None else None for v in vectors]
    groups = _merge_small_groups(rows, vectors, groups)
    for i in range(1, len(groups)):
        if groups[i] is None:  # no voice print: same as the line before
            groups[i] = groups[i - 1]
    return _names_for(rows, groups)


# A "speaker" with less speech than this is almost always one person's voice
# that sounded different for a moment. After Stop it joins the closest voice.
SMALL_SPEAKER_SEC = 4.0


def _merge_small_groups(
    rows: list[dict], vectors: list[np.ndarray | None], groups: list[int | None]
) -> list[int | None]:
    talk: dict[int, float] = {}
    for r, g in zip(rows, groups, strict=True):
        if g is not None:
            talk[g] = talk.get(g, 0.0) + r["end_sec"] - r["start_sec"]
    big = {g for g, sec in talk.items() if sec >= SMALL_SPEAKER_SEC}
    if not big or len(big) == len(talk):
        return groups  # nothing small, or no real voice to join

    def center(g: int) -> np.ndarray:
        vs = [
            v for v, x in zip(vectors, groups, strict=True) if x == g and v is not None
        ]
        c = np.mean(vs, axis=0)
        return c / (np.linalg.norm(c) or 1.0)

    centers = {g: center(g) for g in big}
    merged = list(groups)
    for i, (g, v) in enumerate(zip(groups, vectors, strict=True)):
        if g is not None and g not in big:
            if v is None:
                merged[i] = merged[i - 1] if i > 0 else None
            else:
                merged[i] = max(centers, key=lambda b: float(centers[b] @ v))
    return merged


def _names_for(rows: list[dict], groups: list[int | None]) -> list[str | None]:
    """Group numbers -> names. A typed name wins; else "Speaker N" by first time heard."""
    names: dict[int, str] = {}
    for g in dict.fromkeys(groups):  # in the order they first speak
        if g is None:
            continue
        typed = [
            r["speaker"]
            for r, rg in zip(rows, groups, strict=True)
            if rg == g and r["speaker"] and not is_auto_name(r["speaker"])
        ]
        if typed:
            top = max(set(typed), key=typed.count)
            if typed.count(top) * 2 > sum(1 for rg in groups if rg == g):
                names[g] = top
    number = 0
    for g in dict.fromkeys(groups):
        if g is not None and g not in names:
            number += 1
            names[g] = auto_name(number)
    return [names.get(g) if g is not None else None for g in groups]
