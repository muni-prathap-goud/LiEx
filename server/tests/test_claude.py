"""Tests for app/claude.py and the Claude path in app/llm.py.

The real Claude SDK is used, but the network is fake (httpx2.MockTransport).
So we check the exact request we send, and no test costs money.
"""

import json
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from app import claude, llm
from app.config import settings


def sse(
    texts: list[str], stop_reason: str = "end_turn", model: str = "claude-test"
) -> str:
    """A streamed answer, in the shape the Messages API sends it."""
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
    ]
    for text in texts:
        events.append(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        )
    events += [
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
    )


@pytest.fixture
def fake_claude(monkeypatch):
    """Switch to Claude with a fake network. Returns the list of sent request bodies.

    Set fake_claude.answers to a list of (status, body) the fake gives in order.
    """
    monkeypatch.setattr(llm, "settings", replace(llm.settings, llm_provider="claude"))
    sent: list[dict] = []
    answers: list[tuple[int, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        sent.append(
            body
            | {
                "_path": request.url.path,
                "_beta": request.headers.get("anthropic-beta"),
            }
        )
        status, text = answers.pop(0)
        kind = "text/event-stream" if text.startswith("event:") else "application/json"
        return httpx2.Response(status, text=text, headers={"content-type": kind})

    client = anthropic.Anthropic(
        api_key="test-key",
        base_url="http://claude.test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(
            transport=httpx2.MockTransport(handler)
        ),
    )
    monkeypatch.setattr(claude, "_client", lambda: client)
    return SimpleNamespace(sent=sent, answers=answers)


def error_body(kind: str, message: str) -> str:
    return json.dumps({"type": "error", "error": {"type": kind, "message": message}})


# ---------- Explain ----------


def test_explain_stream_uses_fast_model_without_thinking(fake_claude):
    fake_claude.answers.append((200, sse(["**Meaning:** ", "Talk later."])))

    pieces = list(llm.explain_stream("Let's circle back.", ["We talked."]))

    assert pieces == ["**Meaning:** ", "Talk later."]
    body = fake_claude.sent[0]
    assert body["model"] == settings.claude_explain_model
    assert body["stream"] is True
    assert body["thinking"] == {"type": "disabled"}
    assert body["output_config"] == {"effort": "low"}
    assert "temperature" not in body  # newer models refuse it
    assert "Let's circle back." in body["messages"][0]["content"]
    assert "We talked." in body["messages"][0]["content"]


def test_explain_whole_answer(fake_claude):
    fake_claude.answers.append((200, sse(["  Meaning: ", "Talk later.  "])))
    assert llm.explain("Hi.", []) == "Meaning: Talk later."


def test_explain_refusal_is_an_error(fake_claude):
    fake_claude.answers.append((200, sse([], stop_reason="refusal")))
    with pytest.raises(llm.LLMError, match="would not answer"):
        list(llm.explain_stream("Hi.", []))


def test_explain_empty_answer(fake_claude):
    fake_claude.answers.append((200, sse([])))
    with pytest.raises(llm.LLMError, match="empty"):
        list(llm.explain_stream("Hi.", []))


def test_bad_key_gives_clear_message(fake_claude):
    fake_claude.answers.append(
        (401, error_body("authentication_error", "invalid x-api-key"))
    )
    with pytest.raises(llm.LLMError, match="ANTHROPIC_API_KEY"):
        llm.explain("Hi.", [])


def test_low_credit_message_is_shown(fake_claude):
    message = "Your credit balance is too low to access the Anthropic API."
    fake_claude.answers.append((400, error_body("invalid_request_error", message)))
    with pytest.raises(llm.LLMError, match="credit balance is too low"):
        llm.explain("Hi.", [])


def test_rate_limit_message(fake_claude):
    fake_claude.answers.append((429, error_body("rate_limit_error", "slow down")))
    with pytest.raises(llm.LLMError, match="busy"):
        llm.explain("Hi.", [])


def test_no_key_gives_clear_message(monkeypatch):
    monkeypatch.setattr(llm, "settings", replace(llm.settings, llm_provider="claude"))
    with pytest.raises(llm.LLMError, match="No Claude API key"):
        llm.explain("Hi.", [])


# ---------- Summary ----------


def test_summary_is_one_call_to_big_model_with_fallback(fake_claude, monkeypatch):
    # Even a meeting longer than one Ollama chunk is one call with Claude.
    monkeypatch.setattr(llm, "settings", replace(llm.settings, summary_chunk_words=4))
    summary = "**Budget**\n- Budget is fine.\n- None.\n\n**To do**\n- None."
    fake_claude.answers.append((200, sse([summary])))
    lines = [
        "We talked about the budget today.",
        "The budget is fine.",
        "John: We ship on Friday.",
    ]

    answer = llm.summarize(lines, ["The budget is fine."])

    assert len(fake_claude.sent) == 1
    body = fake_claude.sent[0]
    assert body["model"] == settings.claude_summary_model
    assert body["fallbacks"] == "default"
    assert claude.FALLBACK_BETA in body["_beta"]
    assert "thinking" not in body and "temperature" not in body
    prompt = body["messages"][0]["content"]
    assert all(line in prompt for line in lines)
    # The extra "None." next to a real point is dropped.
    assert answer == "**Budget**\n- Budget is fine.\n\n**To do**\n- None."


def test_summary_cut_off_is_an_error(fake_claude):
    fake_claude.answers.append(
        (200, sse(["**Budget**\n- Bud"], stop_reason="max_tokens"))
    )
    with pytest.raises(llm.LLMError, match="cut off"):
        llm.summarize(["The budget is fine."], [])


# ---------- Words ----------


def test_words_use_json_shape_and_code_checks(fake_claude):
    words = {
        "words": [
            {
                "phrase": "touch base",
                "meaning": "Talk again soon.",
                "example": "Let's touch base.",
            },
            {
                "phrase": "ballpark",
                "meaning": "About.",
                "example": "A ballpark number.",
            },  # never said
            {
                "phrase": "Zentek",
                "meaning": "A company.",
                "example": "Zentek called.",
            },  # a name
        ]
    }
    fake_claude.answers.append((200, sse([json.dumps(words)])))
    lines = ["We touched base with Zentek on Monday.", "The ball is round."]

    found = llm.extract_words(lines)

    assert [w["phrase"] for w in found] == ["touch base"]
    assert len(fake_claude.sent) == 1  # no yes/no check call with Claude
    body = fake_claude.sent[0]
    assert body["model"] == settings.claude_summary_model
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"] == claude.WORDS_SCHEMA


def test_words_of_empty_meeting_need_no_call(fake_claude):
    assert llm.extract_words([]) == []
    assert fake_claude.sent == []


# ---------- Health and warm-up ----------


def test_check_asks_about_the_model(fake_claude):
    model = {
        "type": "model",
        "id": settings.claude_explain_model,
        "display_name": "Haiku",
        "created_at": "2026-01-01T00:00:00Z",
    }
    fake_claude.answers.append((200, json.dumps(model)))
    llm.check_llm()  # no error
    assert fake_claude.sent[0]["_path"].endswith(
        f"/models/{settings.claude_explain_model}"
    )


def test_no_warm_up_with_claude(fake_claude):
    llm.warm_up()
    assert fake_claude.sent == []


def test_engine_name():
    assert llm.engine_name().startswith("Ollama (")


def test_api_key_is_never_printed():
    assert "anthropic_api_key" not in repr(
        replace(settings, anthropic_api_key="secret")
    )
