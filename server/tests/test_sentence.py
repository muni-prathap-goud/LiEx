"""Tests for app/sentence.py."""

import pytest

from app.sentence import Sentence, Word, split_text, split_words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hi John. The deadline is Friday.", ["Hi John.", "The deadline is Friday."]),
        ("Is it done? Yes! Good.", ["Is it done?", "Yes!", "Good."]),
        ("Mr. Smith will join. Dr. Lee too.", ["Mr. Smith will join.", "Dr. Lee too."]),
        ("We ship to the U.S.A. and Canada.", ["We ship to the U.S.A. and Canada."]),
        ("The score is 3.5 now. Nice.", ["The score is 3.5 now.", "Nice."]),
        ("Call at 5 p.m. today. Thanks.", ["Call at 5 p.m. today.", "Thanks."]),
        ("Ask J. K. Rowling. Then stop.", ["Ask J. K. Rowling.", "Then stop."]),
        ("Use tools, e.g. Jira. Okay.", ["Use tools, e.g. Jira.", "Okay."]),
        ("So... we wait. Fine.", ["So... we wait.", "Fine."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("and then we will", ["and then we will"]),
        ("", []),
        ("   ", []),
    ],
)
def test_split_text(text, expected):
    assert split_text(text) == expected


def test_split_words_keeps_times():
    words = [
        Word(" Hi", 0.0, 0.3),
        Word(" John.", 0.3, 0.8),
        Word(" The", 1.2, 1.4),
        Word(" deadline", 1.4, 1.9),
        Word(" is", 1.9, 2.0),
        Word(" Friday.", 2.0, 2.6),
    ]
    assert split_words(words) == [
        Sentence("Hi John.", 0.0, 0.8),
        Sentence("The deadline is Friday.", 1.2, 2.6),
    ]


def test_split_words_last_part_without_dot():
    words = [Word("Okay.", 0.0, 0.5), Word("and", 0.6, 0.8), Word("then", 0.8, 1.0)]
    assert split_words(words) == [
        Sentence("Okay.", 0.0, 0.5),
        Sentence("and then", 0.6, 1.0),
    ]


def test_split_words_skips_empty_words():
    words = [Word(" ", 0.0, 0.1), Word("Hi.", 0.1, 0.4)]
    assert split_words(words) == [Sentence("Hi.", 0.1, 0.4)]
