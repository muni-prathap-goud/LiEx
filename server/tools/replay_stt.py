"""Run speech to text again on the kept recordings, with other settings, and compare.

For each kept recording (AUDIO_KEEP_DAYS), the audio goes through the same live
steps as in the meeting (0.5 s pieces, the cutter, Parakeet, WORD_FIXES). This is
done once for each setting you ask for. Then it prints, per setting, how many lines
came out and how often each word of the word list (WHISPER_WORDS) was written.

A list word that shows up where nobody said it means the boost is too strong.
A real name that disappears means it is too weak.

Prints counts only. --show also prints the lines that have a list word, on your
own screen only. Run from server/:
    .venv/bin/python -m tools.replay_stt --session 68 --boost 3 2 --drop-short
    .venv/bin/python -m tools.replay_stt --session 68 --boost 2 --show
"""

import argparse
import re

import numpy as np

from app import db, live, speakers, stt
from app.config import settings

FRAME = int(0.5 * stt.SAMPLE_RATE)  # the phone sends 0.5 s pieces


def is_short(word: str) -> bool:
    """Short letter words like "ISP" or "PMM". They sound like many normal syllables."""
    return word.isupper() and len(word) <= 4


def use(boost: float, words: list[str]) -> None:
    """Change the speech settings for this run only (settings are frozen on purpose)."""
    object.__setattr__(settings, "stt_boost", boost)
    object.__setattr__(settings, "whisper_words", ", ".join(words))
    stt._parakeet_decoding.cache_clear()  # it was built with the old settings


def transcribe(audio: np.ndarray) -> list[str]:
    """The same steps as live listening: 0.5 s pieces in, lines out."""
    transcriber = live.LiveTranscriber()
    lines = []
    for i in range(0, audio.size, FRAME):
        lines += [s.text for s in transcriber.add_audio(audio[i : i + FRAME])]
    lines += [s.text for s in transcriber.finish()]
    return lines


def count(word: str, lines: list[str]) -> int:
    pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    return sum(len(pattern.findall(line)) for line in lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, help="only this session")
    parser.add_argument(
        "--boost",
        type=float,
        nargs="+",
        default=[settings.stt_boost],
        help="one or more boost values to try, like: 3 2",
    )
    parser.add_argument(
        "--drop-short",
        action="store_true",
        help="also try each boost without the short letter words (ISP, PMM, ...)",
    )
    parser.add_argument(
        "--show", action="store_true", help="print the lines that have a list word"
    )
    args = parser.parse_args()

    if settings.stt_engine != "parakeet":
        print("This tool tests the Parakeet boost. Set STT_ENGINE=parakeet.")
        return
    words = stt.word_list()
    runs = [(f"boost {b:g}", b, words) for b in args.boost]
    if args.drop_short:
        long_words = [w for w in words if not is_short(w)]
        runs += [(f"boost {b:g}, no short", b, long_words) for b in args.boost]

    conn = db.connect()
    paths = sorted(settings.audio_dir.glob("session-*.pcm"))
    if not paths:
        print(f"No kept recordings in {settings.audio_dir}.")
        return
    for path in paths:
        session_id = int(path.stem.split("-")[1])
        if args.session and session_id != args.session:
            continue
        audio = speakers.load_audio(session_id)
        if audio is None:
            continue
        saved = [row["text"] for row in db.get_lines(conn, session_id)]
        results = [("saved (live)", saved)]
        for label, boost, run_words in runs:
            use(boost, run_words)
            results.append((label, transcribe(audio)))

        print(f"\nsession {session_id} ({audio.size / stt.SAMPLE_RATE / 60:.1f} min)")
        width = max(len(label) for label, _ in results)
        print(f"  {'':<14}" + "".join(f"{label:>{width + 2}}" for label, _ in results))
        print(
            f"  {'lines':<14}" + "".join(f"{len(r):>{width + 2}}" for _, r in results)
        )
        for word in words:
            counts = [count(word, lines) for _, lines in results]
            if any(counts):
                mark = " (short)" if is_short(word) else ""
                print(
                    f"  {word + mark:<14}"
                    + "".join(f"{c:>{width + 2}}" for c in counts)
                )
        if args.show:
            for label, lines in results:
                print(f"  --- {label}")
                for line in lines:
                    if any(count(w, [line]) for w in words):
                        print(f"    {line}")


if __name__ == "__main__":
    main()
