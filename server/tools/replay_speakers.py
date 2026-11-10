"""Run the speaker engine again on the kept recordings and compare.

For every session whose audio is still on this Mac (AUDIO_KEEP_DAYS), this
prints, per session:
- how many lines the after-Stop pass changed, compared with the live labels
- how many lines a fresh run (the code as it is now) labels differently from
  what is saved, which shows the effect of a code or settings change
- how well the fresh run agrees with names you typed by hand (the truth)

Never prints transcript text. Run from server/:
    .venv/bin/python -m tools.replay_speakers [--session 45] [--engine embeddings]
"""

import argparse
from collections import Counter

from app import db, speakers
from app.config import settings


def typed_name_score(rows: list[dict], labels: list[str | None]) -> str:
    """Lines with a hand-typed name are the truth. How many does the run get right?

    Each engine label is matched to the typed name it goes with most often.
    """
    typed = [
        (r["speaker"], lab)
        for r, lab in zip(rows, labels, strict=True)
        if r["speaker"] and not speakers.is_auto_name(r["speaker"])
    ]
    if not typed:
        return "no typed names"
    best: dict[str, str] = {}
    for lab, _ in Counter((lab, name) for name, lab in typed).most_common():
        best.setdefault(lab[0], lab[1])
    right = sum(1 for name, lab in typed if best.get(lab) == name)
    return f"{right}/{len(typed)} typed-name lines right"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, help="only this session")
    parser.add_argument(
        "--engine", choices=["nemotron", "embeddings"], default=settings.speaker_engine
    )
    args = parser.parse_args()

    conn = db.connect()
    paths = sorted(settings.audio_dir.glob("session-*.pcm"))
    if not paths:
        print(f"No kept recordings in {settings.audio_dir}.")
        return
    for path in paths:
        session_id = int(path.stem.split("-")[1])
        if args.session and session_id != args.session:
            continue
        rows = conn.execute(
            "SELECT id, start_sec, end_sec, speaker, speaker_live FROM lines"
            " WHERE session_id = %s ORDER BY start_sec, id",
            (session_id,),
        ).fetchall()
        session = db.get_session(conn, session_id)
        audio = speakers.load_audio(session_id)
        if not rows or session is None or audio is None:
            continue
        if args.engine == "nemotron":
            fresh = speakers._nemotron_labels_for(rows, audio, session["max_speakers"])
        else:
            fresh = speakers._labels_for(rows, audio, session["max_speakers"])
        changed = sum(
            1 for r in rows if r["speaker_live"] and r["speaker"] != r["speaker_live"]
        )
        differs = sum(
            1 for r, lab in zip(rows, fresh, strict=True) if lab != r["speaker"]
        )
        print(
            f"session {session_id}: {len(rows)} lines, {audio.size / 16000 / 60:.1f} min | "
            f"speakers live {len({r['speaker_live'] for r in rows} - {None})}, "
            f"after Stop {len({r['speaker'] for r in rows} - {None})}, "
            f"fresh run {len(set(fresh) - {None})} | "
            f"after-Stop changed {changed} live labels | "
            f"fresh run differs from saved on {differs} lines | {typed_name_score(rows, fresh)}"
        )


if __name__ == "__main__":
    main()
