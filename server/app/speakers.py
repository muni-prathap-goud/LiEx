"""Who is speaking: speaker labels, live and after Stop, and the meeting audio file.

Two engines, picked with SPEAKER_ENGINE in .env:
- nemotron (default): NVIDIA Nemotron-3-Diarization, one model that listens to the
  whole conversation and sorts the voices. It runs on the Mac's graphics chip
  through PyTorch. Live, it scores every 10 ms of audio: "slot 0 is talking now".
  Slots are numbered by who spoke first, so slot 0 = "Speaker 1".
- embeddings: the older way. Each line gets a voice print (sherpa-onnx), compared
  with the voices heard so far. Light, but weak on short lines and far-away sound.

After Stop: all lines are labeled again with the saved audio (more accurate), and
the audio file is deleted. Names the user typed (like "John") are never changed.
"""

import logging
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import psycopg
import sherpa_onnx

from app import db, stt
from app.config import settings

log = logging.getLogger(__name__)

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
        diarizer = _diarizers.get(session_id)
    if tracker is not None:
        tracker.rename(old, new)
    if diarizer is not None:
        diarizer.rename(old, new)


def forget(session_id: int) -> None:
    with _trackers_lock:
        _trackers.pop(session_id, None)
        _diarizers.pop(session_id, None)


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


def delete_old_audio() -> int:
    """Delete kept recordings older than AUDIO_KEEP_DAYS. Returns how many.

    With AUDIO_KEEP_DAYS > 0 the audio stays after Stop, so the speaker engine
    can be tested again on real meetings (tools/replay_speakers.py). KEEP_AUDIO=true
    keeps everything forever (testing only).
    """
    if settings.keep_audio or settings.audio_keep_days <= 0:
        return 0
    cutoff = time.time() - settings.audio_keep_days * 86400
    removed = 0
    for path in settings.audio_dir.glob("session-*.pcm"):
        if path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)
            removed += 1
    return removed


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
        max_speakers = session["max_speakers"] if session else None
        if settings.speaker_engine == "nemotron":
            labels = _nemotron_labels_for(rows, audio, max_speakers)
        else:
            labels = _labels_for(rows, audio, max_speakers)
        changes = [
            (row["id"], name)
            for row, name in zip(rows, labels, strict=True)
            if not row["speaker"] or is_auto_name(row["speaker"])
            if name != row["speaker"]
        ]
        db.set_speakers(conn, changes)
        # Counts only, never text: lets us see what the after-Stop pass did.
        log.info(
            "session %s: speaker check after Stop changed %d of %d lines",
            session_id,
            len(changes),
            len(rows),
        )
    if not settings.keep_audio and settings.audio_keep_days <= 0:
        delete_audio(session_id)
    delete_old_audio()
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


# ---------- Nemotron-3-Diarization ----------
# The model gives, for every 10 ms of audio, how sure it is that each of 8 speaker
# slots is talking. We keep that timeline for the whole session and read it when a
# line is finished: the slot that talks most during the line is the speaker.

FRAME_SEC = 0.01  # one score per 10 ms
FRAME_SAMPLES = int(FRAME_SEC * SAMPLE_RATE)
ACTIVE = 0.5  # a slot is "talking" when its score is above this
QUICK_SEC = 0.5  # the quick name looks at the last half second

_nemotron: tuple | None = None  # (processor, model, device)
_nemotron_lock = threading.Lock()  # one model call at a time


def get_diarizer() -> tuple:
    """Load Nemotron-3-Diarization once (processor, model, device). Called at startup."""
    global _nemotron
    with _nemotron_lock:
        if _nemotron is None:
            import torch
            from transformers import AutoModelForAudioFrameClassification, AutoProcessor

            if settings.whisper_offline:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never ask the internet
            try:
                processor = AutoProcessor.from_pretrained(settings.nemotron_model)
                model = AutoModelForAudioFrameClassification.from_pretrained(
                    settings.nemotron_model
                )
            except Exception as error:
                if settings.whisper_offline:
                    raise RuntimeError(
                        f"Speaker model {settings.nemotron_model} is not on this Mac "
                        "yet. Set WHISPER_OFFLINE=false in server/.env, start the "
                        "server once to download it, then set it back to true."
                    ) from error
                raise
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _nemotron = (processor, model.to(device).eval(), device)
        return _nemotron


class LiveDiarizer:
    """The speaker timeline of one session, built while the audio comes in.

    Audio is cut into the chunks the model wants (about 0.65 s each in the
    "very_low_latency" mode). Each chunk gives 10 ms scores for 8 speaker slots.
    A reconnect can jump in time: `marks` remember which frame is which session
    second, so a line's time can be mapped to frames.
    """

    def __init__(self, max_speakers: int | None = None) -> None:
        processor, _model, _device = get_diarizer()
        self.max_speakers = max_speakers
        self._mode = settings.speaker_latency
        self._names: dict[int, str] = {}  # slot -> name (only the renamed ones)
        self._last: str | None = None
        self._buffer = np.zeros(0, dtype=np.float32)
        self._fed = 0  # samples given to the model so far
        self._mel_idx = 0  # the model's own chunk counter
        self._first = True
        self._cache = None  # the model's memory of the speakers
        self._scores = np.zeros((0, 8), dtype=np.float32)  # frames x slots
        self._marks: list[tuple[int, float]] = []  # (frame index, session second)
        self._expected_sec: float | None = None
        self._lock = threading.Lock()
        processor.set_streaming_mode(self._mode)

    # ----- audio in -----

    def add(self, start_sec: float, samples: np.ndarray) -> None:
        """New audio that starts at `start_sec` (session time)."""
        with self._lock:
            total = self._fed + self._buffer.size
            if self._expected_sec is None or abs(start_sec - self._expected_sec) > 0.1:
                self._marks.append((total // FRAME_SAMPLES, start_sec))  # a time jump
            self._expected_sec = start_sec + samples.size / SAMPLE_RATE
            self._buffer = np.concatenate([self._buffer, samples.astype(np.float32)])
            self._run_ready_chunks(last=False)

    def finish(self) -> None:
        """The stream ended: score what is left in the buffer."""
        with self._lock:
            self._run_ready_chunks(last=True)

    def _run_ready_chunks(self, last: bool) -> None:
        processor, model, device = get_diarizer()
        processor.set_streaming_mode(self._mode)
        while True:
            if self._first:
                start, size = 0, processor.num_samples_first_audio_chunk
            else:
                start = processor.audio_chunk_start(self._mel_idx) - self._fed_base
                size = processor.num_samples_per_audio_chunk
            if start + size <= self._buffer.size:
                self._score(
                    processor, model, device, self._buffer[start : start + size], False
                )
                self._advance(processor, start, size)
                continue
            if last and self._buffer.size > start:
                self._score(processor, model, device, self._buffer[start:], True)
                self._advance(processor, start, self._buffer.size - start)
            return

    @property
    def _fed_base(self) -> int:
        """Where the buffer starts, in the model's own sample counting."""
        return self._fed

    def _advance(self, processor, start: int, size: int) -> None:
        if self._first:
            self._first = False
        self._mel_idx += processor.num_mel_frames_per_step
        # Keep only the audio the next chunk still needs. Chunks overlap a little.
        next_start = processor.audio_chunk_start(self._mel_idx) - self._fed
        drop = max(0, min(next_start, self._buffer.size))
        self._buffer = self._buffer[drop:]
        self._fed += drop

    def _score(self, processor, model, device, chunk: np.ndarray, last: bool) -> None:
        import torch

        inputs = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=self._first,
            is_last_audio_chunk=last,
        ).to(device, dtype=model.dtype)
        with _nemotron_lock, torch.inference_mode():
            out = model(**inputs, speaker_cache=self._cache)
            probs = torch.sigmoid(out.logits[0]).float().cpu().numpy()
        self._cache = out.speaker_cache
        self._scores = np.concatenate([self._scores, probs])

    # ----- names out -----

    def _frames(self, start_sec: float, end_sec: float) -> np.ndarray:
        """The scores between two session times."""
        a, b = self._frame_at(start_sec), self._frame_at(end_sec)
        return self._scores[max(0, a) : max(0, b)]

    def _frame_at(self, sec: float) -> int:
        mark_frame, mark_sec = 0, 0.0
        for frame, at in self._marks:
            if at <= sec:
                mark_frame, mark_sec = frame, at
        return mark_frame + round((sec - mark_sec) / FRAME_SEC)

    def _slot_in(self, frames: np.ndarray) -> int | None:
        if frames.size == 0:
            return None
        talk = (frames > ACTIVE).sum(axis=0)
        if self.max_speakers:
            talk = talk[: self.max_speakers]
        slot = int(talk.argmax())
        return slot if talk[slot] > 0 else None

    def name_of(self, slot: int) -> str:
        return self._names.get(slot, auto_name(slot + 1))

    def label(self, start_sec: float, end_sec: float) -> str | None:
        """The speaker of a line. Nobody scored: same as the line before."""
        with self._lock:
            slot = self._slot_in(self._frames(start_sec, end_sec))
            if slot is not None:
                self._last = self.name_of(slot)
            return self._last

    def speaking_now(self) -> tuple[float, float, str] | None:
        """Who talked in the last half second: (start, end, name), or None."""
        with self._lock:
            if self._scores.shape[0] == 0 or not self._marks:
                return None
            frames = self._scores[-int(QUICK_SEC / FRAME_SEC) :]
            slot = self._slot_in(frames)
            if slot is None:
                return None
            end = self._sec_at(self._scores.shape[0])
            return end - QUICK_SEC, end, self.name_of(slot)

    def _sec_at(self, frame: int) -> float:
        mark_frame, mark_sec = 0, 0.0
        for f, at in self._marks:
            if f <= frame:
                mark_frame, mark_sec = f, at
        return mark_sec + (frame - mark_frame) * FRAME_SEC

    def rename(self, old: str, new: str) -> None:
        with self._lock:
            for slot in range(8):
                if self.name_of(slot) == old:
                    self._names[slot] = new
            if self._last == old:
                self._last = new


_diarizers: dict[int, LiveDiarizer] = {}


def diarizer_for(session_id: int, max_speakers: int | None = None) -> LiveDiarizer:
    """One live diarizer per open session. Kept in memory, so a reconnect keeps the voices."""
    with _trackers_lock:
        if session_id not in _diarizers:
            _diarizers[session_id] = LiveDiarizer(max_speakers)
        diarizer = _diarizers[session_id]
        if max_speakers is not None:
            diarizer.max_speakers = max_speakers
        return diarizer


def _nemotron_labels_for(
    rows: list[dict], audio: np.ndarray, max_speakers: int | None
) -> list[str | None]:
    """After Stop: one pass over the saved audio, then one label per line.

    The saved audio sits at session time (gaps are silence), so frame k is
    session second k / 100. The pass is streaming, chunk by chunk, with the
    "low_latency" (1 s) setting: steady memory even for a long meeting.
    """
    scorer = LiveDiarizer(max_speakers)
    scorer._mode = "low_latency"
    step = SAMPLE_RATE * 10  # 10 s at a time, any size works
    for i in range(0, audio.size, step):
        scorer.add(i / SAMPLE_RATE, audio[i : i + step])
    scorer.finish()
    groups = []
    for r in rows:
        slot = scorer._slot_in(scorer._frames(r["start_sec"], r["end_sec"]))
        groups.append(slot if slot is not None else (groups[-1] if groups else None))
    return _names_for(rows, groups)
