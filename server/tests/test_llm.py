"""Tests for app/llm.py and app/prompts.py.

Most tests use a fake Ollama (httpx.MockTransport), so they are fast.
One test uses the real Ollama. It is skipped if Ollama is not running.
"""

import json
from dataclasses import replace

import httpx
import pytest

from app import llm
from app.config import settings
from app.prompts import (
    build_combine_prompt,
    build_explain_prompt,
    build_explain_turn_prompt,
    build_summary_prompt,
    build_words_prompt,
)


def fake_client(handler) -> httpx.Client:
    return httpx.Client(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )


# ---------- Prompt ----------


def test_prompt_has_sentence_and_context():
    prompt = build_explain_prompt("Let's circle back.", ["We talked.", "It went well."])
    assert 'Sentence: "Let\'s circle back."' in prompt
    assert "the last 2 lines just before it" in prompt
    assert '"We talked. It went well."' in prompt
    assert "Meaning:" in prompt and "Tricky words:" in prompt and "Example:" in prompt


def test_prompt_without_context():
    prompt = build_explain_prompt("Hello.", [])
    assert '"(none)"' in prompt


def test_turn_prompt_has_speaker_text_and_context():
    prompt = build_explain_turn_prompt(
        "We should plan for Europe. It is not a small thing.", "Anna", ["Price is 12."]
    )
    assert (
        'What Anna said: "We should plan for Europe. It is not a small thing."'
        in prompt
    )
    assert "the last 1 lines just before it" in prompt
    assert '"Price is 12."' in prompt
    assert "In short:" in prompt and "Main point:" in prompt
    assert "Tricky phrases:" in prompt


def test_turn_prompt_without_speaker_or_context():
    prompt = build_explain_turn_prompt("Hello there.", None, [])
    assert 'What the speaker said: "Hello there."' in prompt
    assert '"(none)"' in prompt


# ---------- Fake Ollama ----------


def test_explain_sends_model_and_returns_answer():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"response": "  Meaning: Talk later.  "})

    answer = llm.explain("Let's circle back.", [], client=fake_client(handler))

    assert answer == "Meaning: Talk later."
    assert sent["model"] == settings.ollama_model
    assert sent["stream"] is False
    assert sent["keep_alive"] == settings.ollama_keep_alive
    assert "Let's circle back." in sent["prompt"]


def test_ollama_not_running():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(llm.LLMError, match="Ollama is not running"):
        llm.explain("Hi.", [], client=fake_client(handler))


def test_model_not_pulled():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with pytest.raises(llm.LLMError, match="ollama pull"):
        llm.explain("Hi.", [], client=fake_client(handler))


def test_ollama_too_slow():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(llm.LLMError, match="too long"):
        llm.explain("Hi.", [], client=fake_client(handler))


def test_empty_answer():
    def handler(request):
        return httpx.Response(200, json={"response": "   "})

    with pytest.raises(llm.LLMError, match="empty"):
        llm.explain("Hi.", [], client=fake_client(handler))


def test_check_ollama_finds_model():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": settings.ollama_model}]})

    llm.check_ollama(client=fake_client(handler))  # no error


def test_check_ollama_model_missing():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "other:1b"}]})

    with pytest.raises(llm.LLMError, match="ollama pull"):
        llm.check_ollama(client=fake_client(handler))


# ---------- Real Ollama ----------


def _ollama_ready() -> bool:
    try:
        llm.check_ollama()
        return True
    except llm.LLMError:
        return False


@pytest.mark.skipif(
    not _ollama_ready(), reason="Ollama is not running or model not pulled"
)
def test_real_ollama_explains_idiom():
    answer = llm.explain(
        "Let's circle back on this next week.", ["The budget is not ready."]
    )
    assert "Meaning" in answer


# ---------- Streaming and warm-up ----------


def ndjson(*objects) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objects)


def test_explain_stream_gives_pieces():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        body = ndjson(
            {"response": "**Meaning:**", "done": False},
            {"response": " Talk later.", "done": False},
            {"response": "", "done": True},
        )
        return httpx.Response(200, content=body)

    pieces = list(
        llm.explain_stream("Let's circle back.", [], client=fake_client(handler))
    )

    assert pieces == ["**Meaning:**", " Talk later."]
    assert sent["stream"] is True
    assert "Let's circle back." in sent["prompt"]


def test_explain_turn_stream_sends_turn_prompt():
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        body = ndjson(
            {"response": "In short: plan now.", "done": False},
            {"response": "", "done": True},
        )
        return httpx.Response(200, content=body)

    pieces = list(
        llm.explain_turn_stream(
            "We should plan now.", "Anna", [], client=fake_client(handler)
        )
    )

    assert pieces == ["In short: plan now."]
    assert 'What Anna said: "We should plan now."' in sent["prompt"]


def test_explain_stream_ollama_not_running():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(llm.LLMError, match="Ollama is not running"):
        list(llm.explain_stream("Hi.", [], client=fake_client(handler)))


def test_explain_stream_model_not_pulled():
    def handler(request):
        return httpx.Response(404, content=b'{"error": "model not found"}')

    with pytest.raises(llm.LLMError, match="ollama pull"):
        list(llm.explain_stream("Hi.", [], client=fake_client(handler)))


def test_explain_stream_empty_answer():
    def handler(request):
        return httpx.Response(200, content=ndjson({"response": "", "done": True}))

    with pytest.raises(llm.LLMError, match="empty"):
        list(llm.explain_stream("Hi.", [], client=fake_client(handler)))


def test_warm_up_loads_model_without_a_prompt():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    llm.warm_up(client=fake_client(handler))

    assert sent == {
        "model": settings.ollama_model,
        "keep_alive": settings.ollama_keep_alive,
    }


def test_warm_up_ignores_errors():
    def handler(request):
        raise httpx.ConnectError("refused")

    llm.warm_up(client=fake_client(handler))  # no error


@pytest.mark.skipif(
    not _ollama_ready(), reason="Ollama is not running or model not pulled"
)
def test_real_ollama_streams():
    pieces = list(llm.explain_stream("Let's touch base on Friday.", []))
    assert len(pieces) > 3
    assert "Meaning" in "".join(pieces)


# ---------- Summary ----------


def test_split_into_chunks_keeps_lines_whole():
    lines = ["one two three", "four five", "six seven eight nine", "ten"]
    chunks = llm.split_into_chunks(lines, max_words=5)
    assert chunks == ["one two three\nfour five", "six seven eight nine\nten"]


def test_split_long_line_gets_own_chunk():
    lines = ["a b", "c d e f g h i", "j"]
    assert llm.split_into_chunks(lines, max_words=3) == ["a b", "c d e f g h i", "j"]


def test_split_empty():
    assert llm.split_into_chunks([], max_words=10) == []


def test_combine_prompt_has_parts_and_starred():
    prompt = build_combine_prompt(["- A", "- B"], ["John: Ship on Friday."])
    assert "Part 1:\n- A" in prompt and "Part 2:\n- B" in prompt
    assert "- John: Ship on Friday." in prompt
    assert "**To do**" in prompt and "**Decisions**" in prompt
    assert "**Starred lines**" in prompt
    assert "join it into one topic" in prompt


def test_combine_prompt_without_starred_has_no_starred_section():
    prompt = build_combine_prompt(["- A"], [])
    assert "Starred lines" not in prompt


def test_summary_prompt_has_lines_and_rules():
    prompt = build_summary_prompt("We ship on Friday.\nAnna: I write notes.", [])
    assert "We ship on Friday.\nAnna: I write notes." in prompt
    assert "Group the points by topic" in prompt
    assert "give the final result" in prompt
    assert "Do not invent names, decisions or tasks" in prompt
    assert 'write "None." if there are none' in prompt
    assert "Starred lines" not in prompt


def test_summarize_short_meeting_is_one_call():
    prompts = []
    temps = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts.append(body["prompt"])
        temps.append(body["options"]["temperature"])
        return httpx.Response(200, json={"response": "**Release**\n- Friday."})

    lines = ["We ship on Friday.", "Anna writes the notes."]
    answer = llm.summarize(lines, ["We ship on Friday."], client=fake_client(handler))

    assert len(prompts) == 1
    assert temps == [0.0]
    assert "We ship on Friday.\nAnna writes the notes." in prompts[0]
    assert "- We ship on Friday." in prompts[0]  # the starred line
    assert answer == "**Release**\n- Friday."


def test_summarize_one_call_per_chunk_then_combine(monkeypatch):
    monkeypatch.setattr(llm, "settings", replace(llm.settings, summary_chunk_words=4))
    prompts = []

    def handler(request: httpx.Request) -> httpx.Response:
        prompts.append(json.loads(request.content)["prompt"])
        return httpx.Response(200, json={"response": f"summary {len(prompts)}"})

    lines = ["We ship on Friday.", "Anna writes the notes.", "Budget is fine."]
    answer = llm.summarize(lines, ["Budget is fine."], client=fake_client(handler))

    # 3 lines of 4, 4 and 3 words with max 4 words → 3 chunks, then 1 combine call.
    assert len(prompts) == 4
    assert "We ship on Friday." in prompts[0]
    assert "Summarize this part of a meeting" in prompts[0]
    assert "Combine them" in prompts[3]
    assert "Part 3:\nsummary 3" in prompts[3]
    assert "- Budget is fine." in prompts[3]
    assert answer == "summary 4"


# ---------- Words ----------


def test_words_prompt_asks_for_json():
    prompt = build_words_prompt("Let's touch base.", 15)
    assert (
        '{"words": [{"phrase": "...", "meaning": "...", "example": "..."}]}' in prompt
    )
    assert "At most 15 items" in prompt
    assert "Let's touch base." in prompt


def test_parse_words_object_and_list():
    item = {"phrase": "touch base", "meaning": "Talk briefly.", "example": "Hi."}
    assert llm.parse_words(json.dumps({"words": [item]})) == [item]
    assert llm.parse_words(json.dumps([item])) == [item]


def test_parse_words_skips_incomplete_items():
    answer = json.dumps(
        {
            "words": [
                {"phrase": "x"},
                "bad",
                {"phrase": " ok ", "meaning": " fine ", "example": ""},
            ]
        }
    )
    assert llm.parse_words(answer) == [
        {"phrase": "ok", "meaning": "fine", "example": None}
    ]


def test_parse_words_bad_shape():
    with pytest.raises(ValueError):
        llm.parse_words("not json")
    with pytest.raises(ValueError):
        llm.parse_words('{"answer": "none"}')


CHECK_MARK = "A learner of English saved these"  # the yes/no check prompt


def words_client(
    answers: list[str], sent: list[dict], drop: tuple[str, ...] = ()
) -> httpx.Client:
    """A fake Ollama that gives these answers, one per call.

    The yes/no check is answered on its own: "no" for the phrases in drop.
    It is not counted in sent.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if CHECK_MARK in body["prompt"]:
            answers_ = [{"phrase": p, "keep": False} for p in drop]
            return httpx.Response(
                200, json={"response": json.dumps({"answers": answers_})}
            )
        sent.append(body)
        return httpx.Response(200, json={"response": answers[len(sent) - 1]})

    return fake_client(handler)


def test_extract_words_keeps_only_said_words_and_no_repeats():
    answer = json.dumps(
        {
            "words": [
                {"phrase": "touch base", "meaning": "Talk briefly.", "example": "a"},
                {"phrase": "Touch base", "meaning": "Again.", "example": "b"},
                {"phrase": "circle back", "meaning": "Made up.", "example": "c"},
                {"phrase": "ballpark", "meaning": "A rough number.", "example": "d"},
            ]
        }
    )
    sent: list[dict] = []
    lines = ["We touched base on Monday.", "Give me a ballpark figure."]

    words = llm.extract_words(lines, client=words_client([answer], sent))

    assert [w["phrase"] for w in words] == ["touch base", "ballpark"]
    assert sent[0]["format"] == "json"
    assert sent[0]["options"]["temperature"] == 0.0


def test_extract_words_tries_again_once_on_bad_json():
    good = json.dumps(
        {"words": [{"phrase": "ballpark", "meaning": "Rough.", "example": "x"}]}
    )
    sent: list[dict] = []
    words = llm.extract_words(
        ["A ballpark number."], client=words_client(["oops", good], sent)
    )
    assert len(sent) == 2
    assert words[0]["phrase"] == "ballpark"


def test_extract_words_gives_up_after_two_bad_answers():
    sent: list[dict] = []
    with pytest.raises(llm.LLMError, match="not valid JSON"):
        llm.extract_words(
            ["A ballpark number."], client=words_client(["oops", "{"], sent)
        )
    assert len(sent) == 2


def test_extract_words_max(monkeypatch):
    monkeypatch.setattr(llm, "settings", replace(llm.settings, words_max=2))
    items = [
        {"phrase": w, "meaning": "m", "example": None}
        for w in ("alpha", "bravo", "charlie")
    ]
    sent: list[dict] = []
    words = llm.extract_words(
        ["alpha bravo charlie"],
        client=words_client([json.dumps({"words": items})], sent),
    )
    assert [w["phrase"] for w in words] == ["alpha", "bravo"]


def test_extract_words_drops_long_phrases():
    items = [
        {"phrase": "unlocked and then after time with the locked one", "meaning": "m"},
        {"phrase": "as of now", "meaning": "At this time."},
    ]
    sent: list[dict] = []
    lines = [
        "First the unlocked and then after time with the locked one.",
        "As of now.",
    ]
    words = llm.extract_words(
        lines, client=words_client([json.dumps({"words": items})], sent)
    )
    assert [w["phrase"] for w in words] == ["as of now"]


# ---------- drop_extra_none ----------


def test_drop_extra_none_only_where_there_are_real_points():
    summary = (
        "**Team lunch**\n- It is on May 3rd.\n\n"
        "**Decisions**\n- None.\n"
        "**To do**\n- Order the new chairs (Tom).\n- None."
    )
    assert llm.drop_extra_none(summary) == (
        "**Team lunch**\n- It is on May 3rd.\n\n"
        "**Decisions**\n- None.\n"
        "**To do**\n- Order the new chairs (Tom)."
    )


def test_drop_extra_none_keeps_plain_none_text():
    assert llm.drop_extra_none("**To do**\nNone.") == "**To do**\nNone."


# ---------- word checks ----------


@pytest.mark.parametrize(
    ("phrase", "said"),
    [
        ("touch base", True),  # "touched base": a small change is fine
        ("circle back", True),  # "circling back"
        ("ballpark", False),  # only "ball" was said: another word
        ("base touch", False),  # the words must come in a row
        ("the ball rolling", True),
        ("rolling stone", False),
    ],
)
def test_was_said_needs_the_words_in_a_row(phrase, said):
    lines = [
        "We touched base on Monday.",
        "Let's get the ball rolling.",
        "Circling back now.",
    ]
    tokens = [[llm._clean(w) for w in line.split()] for line in lines]
    assert llm._was_said(phrase, tokens) is said


@pytest.mark.parametrize(
    ("phrase", "name"),
    [
        ("ABC update", True),  # a short form in capitals
        ("PRs", True),
        ("Zentek park", True),  # a capital in the middle of a sentence
        ("kick off", False),
        ("failover", False),
        ("Okay", False),  # a capital only at the start of a sentence
    ],
)
def test_looks_like_a_name(phrase, name):
    lines = [
        "There is an ABC update at 2 a.m.",
        "We got a couple of PRs going on.",
        "Two games at Zentek park in Ohio.",
        "Okay, let's kick off. There was a failover.",
    ]
    assert llm._looks_like_a_name(phrase, lines) is name


def test_extract_words_drops_what_the_check_says_no_to():
    answer = json.dumps(
        {
            "words": [
                {"phrase": "kick off", "meaning": "Start.", "example": "a"},
                {"phrase": "dibbled", "meaning": "Made up.", "example": "b"},
            ]
        }
    )
    sent: list[dict] = []
    words = llm.extract_words(
        ["Let's kick off.", "I sent dibbled out there."],
        client=words_client([answer], sent, drop=("dibbled",)),
    )
    assert [w["phrase"] for w in words] == ["kick off"]


def test_parse_words_empty_object_means_nothing_found():
    assert llm.parse_words("{}") == []


def test_thinking_is_off_for_models_that_can_think(monkeypatch):
    monkeypatch.setattr(
        llm, "settings", replace(settings, ollama_model="gemma4:12b-it-qat")
    )
    assert llm._body("hi", 0)["think"] is False
    monkeypatch.setattr(llm, "settings", replace(settings, ollama_model="llama3.1:8b"))
    assert "think" not in llm._body("hi", 0)
