"""Turn one session into plain text, to save or send.

Used by GET /sessions/{id}/export. No database code here: api.py reads the rows.
"""

from datetime import datetime

STAR = "★"


def clock(seconds: float) -> str:
    """Seconds from the session start → "m:ss", or "h:mm:ss" for long meetings."""
    total = max(0, int(seconds))
    h, m, s = total // 3600, (total % 3600) // 60, total % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _plain(markdown: str) -> str:
    """Ollama writes **bold**. In a text file the stars only get in the way."""
    return markdown.replace("**", "").strip()


def _when(started_at: datetime, ended_at: datetime | None) -> str:
    """Like: Thursday, November 5, 2026 · 11:59 AM to 12:45 PM (46 min)"""
    start = started_at.astimezone()  # the Mac's own time zone
    text = start.strftime("%A, %B %-d, %Y · %-I:%M %p")
    if ended_at:
        end = ended_at.astimezone()
        minutes = max(1, round((end - start).total_seconds() / 60))
        text += end.strftime(" to %-I:%M %p") + f" ({minutes} min)"
    return text


def _line(row: dict) -> str:
    star = f"{STAR} " if row["starred"] else ""
    speaker = f"{row['speaker']}: " if row["speaker"] else ""
    return f"[{clock(row['start_sec'])}] {star}{speaker}{row['text']}"


def session_text(session: dict, lines: list[dict], words: list[dict]) -> str:
    """The whole session: title, time, summary, words, starred lines, all lines."""
    title = session["title"] or f"Session {session['id']}"
    out = [title, _when(session["started_at"], session["ended_at"]), ""]

    out += [
        "SUMMARY",
        _plain(session["summary"]) if session["summary"] else "No summary yet.",
        "",
    ]

    if words:
        out.append("WORDS AND PHRASES")
        for w in words:
            out.append(f"- {w['phrase']}: {w['meaning']}")
            if w["example"]:
                out.append(f"  Example: {w['example']}")
        out.append("")

    starred = [row for row in lines if row["starred"]]
    if starred:
        out.append("STARRED LINES")
        out += [_line(row) for row in starred]
        out.append("")

    out.append(f"ALL LINES ({len(lines)})")
    out += [_line(row) for row in lines] or ["No lines in this session."]
    return "\n".join(out) + "\n"


def file_name(session: dict) -> str:
    """Like: listen-15-2026-11-05.txt"""
    day = session["started_at"].astimezone().strftime("%Y-%m-%d")
    return f"listen-{session['id']}-{day}.txt"
