"""Tests for app/llm.py and app/prompts.py.

Most tests use a fake Ollama (httpx.MockTransport), so they are fast.
One test uses the real Ollama. It is skipped if Ollama is not running.
"""

import json

import httpx
import pytest

from app import llm
from app.config import settings
from app.prompts import build_explain_prompt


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
