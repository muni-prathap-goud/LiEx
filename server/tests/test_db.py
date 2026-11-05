"""Tests for app/db.py. They use the listen_test database."""

from app import db


def test_init_db_can_run_twice(conn):
    db.init_db(conn)  # the fixture already ran it once
    db.init_db(conn)


def test_add_and_get_line(conn):
    session_id = db.create_session(conn, "Team meeting")
    line_id = db.add_line(conn, session_id, 1.5, 3.0, "Let's meet on Friday.")

    line = db.get_line(conn, line_id)
    assert line["text"] == "Let's meet on Friday."
    assert line["session_id"] == session_id
    assert line["start_sec"] == 1.5
    assert line["end_sec"] == 3.0
    assert line["speaker"] is None
    assert line["starred"] is False


def test_get_missing_line_returns_none(conn):
    assert db.get_line(conn, 999) is None


def test_lines_before_gives_last_n_in_time_order(conn):
    session_id = db.create_session(conn)
    ids = [db.add_line(conn, session_id, i, i + 1, f"Line {i}") for i in range(6)]

    before = db.get_lines_before(conn, ids[5], 3)
    assert [row["text"] for row in before] == ["Line 2", "Line 3", "Line 4"]


def test_lines_before_stays_in_same_session(conn):
    other = db.create_session(conn)
    db.add_line(conn, other, 0, 1, "Other meeting")
    session_id = db.create_session(conn)
    first = db.add_line(conn, session_id, 0, 1, "First line")

    assert db.get_lines_before(conn, first, 3) == []


def test_explanation_is_saved_and_replaced(conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Let's circle back.")

    assert db.get_explanation(conn, line_id) is None

    db.save_explanation(conn, line_id, "First explanation")
    assert db.get_explanation(conn, line_id) == "First explanation"

    # One explanation per line: saving again replaces the old one.
    db.save_explanation(conn, line_id, "Second explanation")
    assert db.get_explanation(conn, line_id) == "Second explanation"
    count = conn.execute("SELECT count(*) AS n FROM explanations").fetchone()["n"]
    assert count == 1


def test_deleting_session_deletes_its_lines(conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "Hello")
    db.save_explanation(conn, line_id, "A greeting")

    conn.execute("DELETE FROM sessions WHERE id = %s", (session_id,))

    assert db.get_line(conn, line_id) is None
    assert db.get_explanation(conn, line_id) is None


def test_search_finds_word_forms(conn):
    session_id = db.create_session(conn, "Weekly sync")
    db.add_line(conn, session_id, 0, 1, "We have two meetings on Friday.")
    db.add_line(conn, session_id, 1, 2, "The budget is fine.")

    results = db.search_lines(conn, "meeting")
    assert [row["text"] for row in results] == ["We have two meetings on Friday."]
    assert results[0]["session_title"] == "Weekly sync"


def test_search_sees_edited_text(conn):
    session_id = db.create_session(conn)
    line_id = db.add_line(conn, session_id, 0, 1, "The deadline is Monday.")
    conn.execute(
        "UPDATE lines SET text = 'The deadline is Friday.' WHERE id = %s", (line_id,)
    )

    assert db.search_lines(conn, "Monday") == []
    assert len(db.search_lines(conn, "Friday")) == 1


def test_search_with_odd_input_does_not_crash(conn):
    assert db.search_lines(conn, '"( & | !') == []


def test_end_session_keeps_first_end_time(conn):
    session_id = db.create_session(conn, "Sync")
    assert db.end_session(conn, session_id) is True
    first = db.get_session(conn, session_id)["ended_at"]
    assert first is not None
    assert db.end_session(conn, session_id) is True
    assert db.get_session(conn, session_id)["ended_at"] == first


def test_end_session_missing(conn):
    assert db.end_session(conn, 999) is False


def test_save_summary(conn):
    session_id = db.create_session(conn)
    db.save_summary(conn, session_id, "- We ship on Friday.")
    assert db.get_session(conn, session_id)["summary"] == "- We ship on Friday."


def test_replace_words_removes_old_ones(conn):
    session_id = db.create_session(conn)
    other = db.create_session(conn)
    db.replace_words(
        conn, other, [{"phrase": "keep me", "meaning": "x", "example": None}]
    )
    db.replace_words(
        conn, session_id, [{"phrase": "old", "meaning": "x", "example": None}]
    )

    db.replace_words(
        conn,
        session_id,
        [
            {
                "phrase": "touch base",
                "meaning": "Talk briefly.",
                "example": "Let's touch base.",
            },
            {"phrase": "ballpark", "meaning": "A rough number.", "example": None},
        ],
    )

    assert [w["phrase"] for w in db.get_words(conn, session_id)] == [
        "touch base",
        "ballpark",
    ]
    assert [w["phrase"] for w in db.get_words(conn, other)] == ["keep me"]
