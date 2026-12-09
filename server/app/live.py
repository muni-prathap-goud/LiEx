"""Live listening: cut a stream of audio into chunks, then into sentence lines.

How it works:
1. Audio comes in small frames (about 0.5 s). We add each frame to a buffer.
2. VAD (voice activity detection) finds where the speech is in the buffer.
3. We cut a chunk when there is a pause (300 ms) after speech,
   or when the buffer reaches 10 s.
4. We put up to 0.5 s of "look-back" audio in front of the chunk, so Whisper hears
   the edge of the first word.
   - After a cut at a pause, the look-back is only silence. We keep all words.
   - After a forced 10 s cut, the look-back is the end of the last chunk.
     We drop the words from that part, so no word is saved twice.

5. Whisper gets the last words said as context. It helps with spelling and punctuation.
6. We drop text Whisper makes up on noise ("Thanks for watching!" on a 0.3 s click).
7. A short line (under 4 words) or a line with no end mark (. ? !) is held for a
   moment. If more speech comes within 2 s, we run Whisper again on the held audio
   plus the new audio together. With the full audio, Whisper itself decides if it is
   one sentence ("It has attendance, fees and transport.") or two ("Hi John. The
   deadline is Friday."). Normal lines are sent at once.

All times are "session time": seconds from the start of the session.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from app import stt
from app.config import settings
from app.sentence import Sentence, Word, is_sentence_end, split_words

SAMPLE_RATE = stt.SAMPLE_RATE

# A little audio we keep around speech, so we do not cut a word too close.
PAD_SEC = 0.1

# When we must cut at 10 s, we look for a cut point in the last 2 seconds:
# first a short pause (100 ms), else the quietest moment (the dip between two words).
SHORT_PAUSE_MS = 100
SEARCH_SEC = 2.0
ENERGY_FRAME = 320  # 20 ms

# How many recent words we give Whisper as context.
CONTEXT_WORDS = 40

# Whisper often "hears" these on noise. We drop them, but only if the chunk is short.
MADE_UP_PHRASES = {
    "thanks for watching",
    "thank you for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "subscribe",
    "you",
    "bye",
    "um",
    "uh",
    "hmm",
}
MADE_UP_MAX_SEC = 1.5

# A line is held (to maybe join the next part) if it has fewer words than this,
# or has no end mark.
HOLD_MIN_WORDS = 4
# We never hold a line that is already this long (seconds).
HOLD_MAX_SEC = 20.0
# While a line is held, cut the next chunk this early (not at MAX_CHUNK_SEC), so the
# join runs soon and the finished sentence goes out. Cheap now: Parakeet is fast.
HELD_MAX_CHUNK_SEC = 2.5
# How much past audio we keep, so we can run Whisper again on a held line.
HISTORY_SEC = 30.0

# Quiet sound (the phone on a table, far from the people) is made louder before the
# speech detector. A real meeting came in at 1/60 of the normal level:
# as recorded, 11 lines came out; made louder, 43 lines.
LEVEL_TARGET = 0.3  # where the loudest recent sound should land (full scale = 1.0)
LEVEL_DECAY = 0.98  # per 0.5 s frame: the remembered peak falls to half in ~17 s
# When we run Whisper again, we start this much before the held line.
RERUN_LEAD_SEC = 0.3


@dataclass(frozen=True)
class Chunk:
    audio: np.ndarray  # look-back + chunk, as float32 samples
    start_sec: float  # session time of audio[0] (start of the look-back)
    keep_from_sec: float  # drop words whose middle is before this session time


def find_speech(audio: np.ndarray, min_silence_ms: int) -> list[tuple[int, int]]:
    """Return the (start, end) sample numbers of each speech part.

    Speech parts shorter than VAD_MIN_SPEECH_MS (a cough, a click) are ignored.
    """
    if audio.size == 0:
        return []
    options = VadOptions(
        min_silence_duration_ms=min_silence_ms,
        min_speech_duration_ms=settings.vad_min_speech_ms,
        speech_pad_ms=0,
    )
    return [(s["start"], s["end"]) for s in get_speech_timestamps(audio, options)]


class AutoLevel:
    """Make quiet sound louder, slowly, so the speech detector hears far voices.

    Normal sound (peak at LEVEL_TARGET or more) is not changed. The gain follows
    the loudest recent sound, so one loud word does not make the next words jump.
    """

    def __init__(self, max_gain: float | None = None) -> None:
        self.max_gain = settings.auto_level_max_gain if max_gain is None else max_gain
        self._peak = 0.0
        self.gain = 1.0

    def apply(self, samples: np.ndarray) -> np.ndarray:
        if self.max_gain <= 1.0 or samples.size == 0:
            return samples
        peak = float(np.abs(samples).max())
        self._peak = max(peak, self._peak * LEVEL_DECAY)
        if self._peak <= 0.0:
            return samples
        self.gain = min(self.max_gain, max(1.0, LEVEL_TARGET / self._peak))
        if self.gain == 1.0:
            return samples
        return np.clip(samples * self.gain, -1.0, 1.0)


class AudioCutter:
    """Collect audio frames. Give back chunks that are ready for Whisper."""

    def __init__(self, start_sec: float = 0.0) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_sec = start_sec  # session time of _buffer[0]
        self._lookback = np.zeros(0, dtype=np.float32)  # audio just before _buffer
        self._last_cut_forced = False
        self._speech_waiting = False  # the buffer has speech that is not cut yet

        self._min_silence = int(settings.vad_min_silence_ms * SAMPLE_RATE / 1000)
        self._max_chunk = int(settings.max_chunk_sec * SAMPLE_RATE)
        self._hurry: int | None = None  # a smaller max chunk, while a line is held
        self._lookback_size = int(settings.lookback_sec * SAMPLE_RATE)
        self._pad = int(PAD_SEC * SAMPLE_RATE)

    @property
    def buffered_sec(self) -> float:
        return self._buffer.size / SAMPLE_RATE

    @property
    def now_sec(self) -> float:
        """Session time at the end of the audio we got so far."""
        return self._buffer_start_sec + self.buffered_sec

    def hurry(self, seconds: float | None) -> None:
        """Cut the next chunks after `seconds` of speech, not MAX_CHUNK_SEC. None = normal."""
        self._hurry = None if seconds is None else int(seconds * SAMPLE_RATE)

    @property
    def _chunk_limit(self) -> int:
        return min(self._max_chunk, self._hurry) if self._hurry else self._max_chunk

    @property
    def speech_waiting(self) -> bool:
        """True if someone is talking right now (speech in the buffer, not cut yet)."""
        return self._speech_waiting

    def add(self, samples: np.ndarray) -> list[Chunk]:
        """Add new audio. Return any chunks that are now ready (often none)."""
        self._buffer = np.concatenate([self._buffer, samples.astype(np.float32)])
        chunks = []
        while (chunk := self._try_cut()) is not None:
            chunks.append(chunk)
        return chunks

    def flush(self) -> list[Chunk]:
        """The stream ended. Return the last chunk if it has speech."""
        chunks = self.add(np.zeros(0, dtype=np.float32))
        if find_speech(self._buffer, settings.vad_min_silence_ms):
            chunks.append(self._take(self._buffer.size, forced=False))
        self._move_forward(self._buffer.size)
        return chunks

    # ---------- inside ----------

    def _try_cut(self) -> Chunk | None:
        speech = find_speech(self._buffer, settings.vad_min_silence_ms)
        size = self._buffer.size
        self._speech_waiting = bool(speech)

        if not speech:
            # Only silence. Keep a little at the end, in case speech starts there.
            if size > self._lookback_size:
                self._move_forward(size - self._lookback_size)
            return None

        # Drop silence before the speech. It becomes look-back audio.
        first_start = speech[0][0]
        if first_start > self._pad:
            self._move_forward(first_start - self._pad)
            return self._try_cut()

        last_end = speech[-1][1]
        if size - last_end >= self._min_silence:
            # A pause after speech: cut here.
            return self._take(min(size, last_end + self._pad), forced=False)

        if size >= self._chunk_limit:
            return self._take(self._forced_cut_point(), forced=True)

        return None

    def _forced_cut_point(self) -> int:
        """The buffer is full. Find the best place to cut in the last 2 seconds."""
        limit = self._chunk_limit
        search_from = max(0, limit - int(SEARCH_SEC * SAMPLE_RATE))
        window = self._buffer[:limit]

        # 1. A short pause in the search area
        parts = find_speech(window, SHORT_PAUSE_MS)
        gaps = [(a[1], b[0]) for a, b in pairwise(parts)]
        gaps = [g for g in gaps if g[0] >= search_from]
        if gaps:
            gap_start, gap_end = gaps[-1]
            return (gap_start + gap_end) // 2

        # 2. Else the quietest 20 ms in the search area
        area = window[search_from:]
        frames = area[: area.size // ENERGY_FRAME * ENERGY_FRAME].reshape(
            -1, ENERGY_FRAME
        )
        quietest = int(np.argmin((frames**2).mean(axis=1)))
        return search_from + quietest * ENERGY_FRAME + ENERGY_FRAME // 2

    def _take(self, cut: int, forced: bool) -> Chunk:
        """Make a chunk from the first `cut` samples of the buffer."""
        start_sec = self._buffer_start_sec - self._lookback.size / SAMPLE_RATE
        # Only after a forced cut does the look-back hold words we already sent.
        keep_from = self._buffer_start_sec if self._last_cut_forced else start_sec
        chunk = Chunk(
            audio=np.concatenate([self._lookback, self._buffer[:cut]]),
            start_sec=start_sec,
            keep_from_sec=keep_from,
        )
        self._move_forward(cut)
        self._last_cut_forced = forced
        self._speech_waiting = False
        if not forced:
            # The next look-back should hold only the silence after this chunk.
            self._lookback = np.zeros(0, dtype=np.float32)
        return chunk

    def _move_forward(self, count: int) -> None:
        """Remove `count` samples from the front of the buffer. Keep the end as look-back."""
        if count <= 0:
            return
        gone = self._buffer[:count]
        self._lookback = np.concatenate([self._lookback, gone])[-self._lookback_size :]
        self._buffer = self._buffer[count:]
        self._buffer_start_sec += count / SAMPLE_RATE


def _plain(text: str) -> str:
    """Lower case, no punctuation: 'Thanks for watching!' -> 'thanks for watching'."""
    return " ".join(
        "".join(c for c in text.lower() if c.isalnum() or c.isspace()).split()
    )


def is_made_up(sentences: list[Sentence], chunk_sec: float) -> bool:
    """True if this short chunk only holds a phrase Whisper often makes up on noise."""
    if chunk_sec > MADE_UP_MAX_SEC:
        return False
    return _plain(" ".join(s.text for s in sentences)) in MADE_UP_PHRASES


def chunk_to_sentences(chunk: Chunk, context: str | None = None) -> list[Sentence]:
    """Run Whisper on one chunk. Return sentences in session time, without look-back words."""
    words = [
        Word(w.text, w.start + chunk.start_sec, w.end + chunk.start_sec)
        for w in stt.transcribe_words(chunk.audio, context)
    ]
    # A word belongs to the look-back if most of it is before keep_from_sec.
    kept = [w for w in words if (w.start + w.end) / 2 >= chunk.keep_from_sec]
    sentences = stt.clean_sentences(split_words(kept))

    chunk_sec = chunk.start_sec + chunk.audio.size / SAMPLE_RATE - chunk.keep_from_sec
    if is_made_up(sentences, chunk_sec):
        return []
    return sentences


# ---------- Hold short lines, and join them with the next part ----------


def has_end_mark(sentence: Sentence) -> bool:
    words = sentence.text.split()
    return bool(words) and is_sentence_end(words[-1])


def should_hold(sentence: Sentence) -> bool:
    """Hold a line that looks cut off: very short, or no end mark."""
    if sentence.end - sentence.start >= HOLD_MAX_SEC:
        return False
    return len(sentence.text.split()) < HOLD_MIN_WORDS or not has_end_mark(sentence)


class LiveTranscriber:
    """Audio frames in, finished sentence lines out. One per live connection.

    add_audio() runs VAD and Whisper, so it is slow. Call it in a thread.
    """

    def __init__(self, start_sec: float = 0.0, context: str = "") -> None:
        self.cutter = AudioCutter(start_sec)
        self._recent_words = context.split()[-CONTEXT_WORDS:]
        # All recent audio, so we can run Whisper again on a held line.
        self._history = np.zeros(0, dtype=np.float32)
        self._history_start_sec = start_sec
        self._held: Sentence | None = None
        self._sent_until_sec = start_sec  # end time of the last line we sent
        self.level = AutoLevel()

    def add_audio(self, samples: np.ndarray) -> list[Sentence]:
        samples = self.level.apply(samples.astype(np.float32))
        self._remember(samples)
        lines = []
        for chunk in self.cutter.add(samples):
            lines += self._handle(chunk)
        return lines + self._send_held_if_quiet()

    def finish(self) -> list[Sentence]:
        """The stream ended. Return all lines that are left."""
        lines = []
        for chunk in self.cutter.flush():
            lines += self._handle(chunk)
        return lines + self._send_held()

    def audio_between(self, start_sec: float, end_sec: float) -> np.ndarray:
        """Recent audio from start_sec to end_sec (session time). For voice prints."""
        start = max(0, int((start_sec - self._history_start_sec) * SAMPLE_RATE))
        end = max(0, int((end_sec - self._history_start_sec) * SAMPLE_RATE))
        return self._history[start:end]

    # ---------- inside ----------

    def _handle(self, chunk: Chunk) -> list[Sentence]:
        lines = []
        held = self._held
        if (
            held is not None
            and chunk.keep_from_sec - held.end > settings.line_join_wait_sec
        ):
            # Too long since the held line. It stands on its own.
            lines += self._send_held()
            held = None

        if held is None:
            sentences = chunk_to_sentences(chunk, self._context())
        else:
            # Run the model again on the held line + this chunk, as one piece of audio.
            self._held = None
            self.cutter.hurry(None)
            chunk_end = chunk.start_sec + chunk.audio.size / SAMPLE_RATE
            sentences = self._rerun(
                max(self._sent_until_sec, held.start - RERUN_LEAD_SEC), chunk_end
            )

        if not sentences:
            return lines
        *finished, last = sentences
        if should_hold(last):
            self._held = last
            self.cutter.hurry(HELD_MAX_CHUNK_SEC)
        else:
            finished.append(last)
        return lines + self._send(finished)

    def _rerun(self, from_sec: float, to_sec: float) -> list[Sentence]:
        """Run Whisper on the audio from `from_sec` to `to_sec` (session time)."""
        start = max(0, int((from_sec - self._history_start_sec) * SAMPLE_RATE))
        end = int((to_sec - self._history_start_sec) * SAMPLE_RATE)
        audio = self._history[start:end]
        offset = self._history_start_sec + start / SAMPLE_RATE
        words = [
            Word(w.text, w.start + offset, w.end + offset)
            for w in stt.transcribe_words(audio, self._context())
        ]
        # Safety: never send words again that are part of a line we already sent.
        kept = [w for w in words if (w.start + w.end) / 2 >= self._sent_until_sec]
        return stt.clean_sentences(split_words(kept))

    def _send_held_if_quiet(self) -> list[Sentence]:
        """Send the held line if no one has talked for a while."""
        if self._held is None or self.cutter.speech_waiting:
            return []
        if self.cutter.now_sec - self._held.end < settings.line_join_wait_sec:
            return []
        return self._send_held()

    def _send_held(self) -> list[Sentence]:
        held, self._held = self._held, None
        self.cutter.hurry(None)
        return self._send([held]) if held is not None else []

    def _send(self, sentences: list[Sentence]) -> list[Sentence]:
        for s in sentences:
            self._sent_until_sec = max(self._sent_until_sec, s.end)
            self._recent_words = (self._recent_words + s.text.split())[-CONTEXT_WORDS:]
        return sentences

    def _context(self) -> str:
        return " ".join(self._recent_words)

    def _remember(self, samples: np.ndarray) -> None:
        """Keep the last HISTORY_SEC of audio (and always the held line's audio)."""
        self._history = np.concatenate([self._history, samples])
        keep_from_sec = (
            self._history_start_sec + self._history.size / SAMPLE_RATE - HISTORY_SEC
        )
        if self._held is not None:
            keep_from_sec = min(keep_from_sec, self._held.start - 1.0)
        drop = int((keep_from_sec - self._history_start_sec) * SAMPLE_RATE)
        if drop > 0:
            self._history = self._history[drop:]
            self._history_start_sec += drop / SAMPLE_RATE
