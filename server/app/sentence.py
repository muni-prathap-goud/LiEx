"""Cut a list of timed words into sentences.

We walk through the words one by one. A word that ends with . ? or ! closes
the sentence, unless it is a short form like "Mr." or "U.S.A.".
Each sentence keeps the start time of its first word and the end time of its last word.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Sentence:
    text: str
    start: float
    end: float


# Short forms that end with a dot but do not end a sentence. Lower case.
ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
    "vs.", "etc.", "approx.", "dept.", "est.", "fig.",
    "inc.", "ltd.", "co.", "corp.", "no.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.",
    "sep.", "sept.", "oct.", "nov.", "dec.",
}  # fmt: skip

# Letters with dots: "J.", "U.S.", "U.S.A.", "e.g.", "i.e.", "a.m.", "p.m."
DOTTED_LETTERS = re.compile(r"^([A-Za-z]\.)+$")

# Quotes and brackets that can come after the last punctuation: Friday."
CLOSING_MARKS = "\"')]”’"


def is_sentence_end(word: str) -> bool:
    """True if this word closes a sentence."""
    core = word.strip().rstrip(CLOSING_MARKS)
    if not core or core[-1] not in ".?!":
        return False
    if core[-1] in "?!":
        return True
    # From here the word ends with "."
    if core.endswith(".."):  # "So..." is a pause, not an end
        return False
    if core.lower() in ABBREVIATIONS:
        return False
    # "J.", "U.S.A.", "p.m." do not end a sentence
    return DOTTED_LETTERS.match(core) is None


def _make_sentence(words: list[Word]) -> Sentence:
    text = " ".join(w.text.strip() for w in words)
    return Sentence(text=text, start=words[0].start, end=words[-1].end)


def split_words(words: list[Word]) -> list[Sentence]:
    """Group timed words into sentences. Words left at the end become the last sentence."""
    sentences: list[Sentence] = []
    current: list[Word] = []
    for word in words:
        if not word.text.strip():
            continue
        current.append(word)
        if is_sentence_end(word.text):
            sentences.append(_make_sentence(current))
            current = []
    if current:
        sentences.append(_make_sentence(current))
    return sentences


def split_text(text: str) -> list[str]:
    """Split plain text into sentences, with the same rules. No times."""
    words = [Word(text=w, start=0.0, end=0.0) for w in text.split()]
    return [s.text for s in split_words(words)]
