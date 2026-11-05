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
    build_summary_prompt,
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
