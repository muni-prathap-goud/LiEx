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

All times are "session time": seconds from the start of the session.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from app import stt
from app.config import settings
from app.sentence import Sentence, Word, split_words

SAMPLE_RATE = stt.SAMPLE_RATE

# A little audio we keep around speech, so we do not cut a word too close.
PAD_SEC = 0.1

# When we must cut at 10 s, we look for a cut point in the last 2 seconds:
# first a short pause (100 ms), else the quietest moment (the dip between two words).
SHORT_PAUSE_MS = 100
SEARCH_SEC = 2.0
ENERGY_FRAME = 320  # 20 ms


@dataclass(frozen=True)
class Chunk:
    audio: np.ndarray  # look-back + chunk, as float32 samples
    start_sec: float  # session time of audio[0] (start of the look-back)
    keep_from_sec: float  # drop words whose middle is before this session time


def find_speech(audio: np.ndarray, min_silence_ms: int) -> list[tuple[int, int]]:
    """Return the (start, end) sample numbers of each speech part."""
    if audio.size == 0:
        return []
    options = VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=0)
    return [(s["start"], s["end"]) for s in get_speech_timestamps(audio, options)]


class AudioCutter:
    """Collect audio frames. Give back chunks that are ready for Whisper."""

    def __init__(self, start_sec: float = 0.0) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start_sec = start_sec  # session time of _buffer[0]
        self._lookback = np.zeros(0, dtype=np.float32)  # audio just before _buffer
        self._last_cut_forced = False

        self._min_silence = int(settings.vad_min_silence_ms * SAMPLE_RATE / 1000)
        self._max_chunk = int(settings.max_chunk_sec * SAMPLE_RATE)
        self._lookback_size = int(settings.lookback_sec * SAMPLE_RATE)
        self._pad = int(PAD_SEC * SAMPLE_RATE)

    @property
    def buffered_sec(self) -> float:
        return self._buffer.size / SAMPLE_RATE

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

        if size >= self._max_chunk:
            return self._take(self._forced_cut_point(), forced=True)

        return None

    def _forced_cut_point(self) -> int:
        """The buffer is full. Find the best place to cut in the last 2 seconds."""
        search_from = self._max_chunk - int(SEARCH_SEC * SAMPLE_RATE)
        window = self._buffer[: self._max_chunk]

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


def chunk_to_sentences(chunk: Chunk) -> list[Sentence]:
    """Run Whisper on one chunk. Return sentences in session time, without look-back words."""
    words = [
        Word(w.text, w.start + chunk.start_sec, w.end + chunk.start_sec)
        for w in stt.transcribe_words(chunk.audio)
    ]
    # A word belongs to the look-back if most of it is before keep_from_sec.
    kept = [w for w in words if (w.start + w.end) / 2 >= chunk.keep_from_sec]
    return stt.round_times(split_words(kept))
