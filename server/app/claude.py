"""Talk to Claude (Anthropic's cloud AI) for the language jobs. Used when LLM_PROVIDER=claude.

Only text goes to Claude: the line to explain with a few lines before it, or the
lines of a meeting for the summary and the words. Never audio.
Speech to text and speakers stay on this Mac.

We never print the text or the answer. We only log how many tokens a call used.
"""

import json
import logging
from collections.abc import Iterator
from functools import cache

import anthropic

from app.config import settings

log = logging.getLogger(__name__)

# Opus may refuse a request (a safety check). Then the API runs the same request
# on another model that Anthropic picks, in the same call. Haiku has no such option.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Explain answers are short (Meaning, Tricky words, Example).
EXPLAIN_MAX_TOKENS = 1024
# Summary and words: enough room for thinking and a long answer.
SUMMARY_MAX_TOKENS = 16000

# The shape of the word list. Claude must answer in exactly this shape.
WORDS_SCHEMA = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "phrase": {"type": "string"},
                    "meaning": {"type": "string"},
                    "example": {"type": "string"},
                },
                "required": ["phrase", "meaning", "example"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["words"],
    "additionalProperties": False,
}


class ClaudeError(RuntimeError):
    """Claude could not answer. The message is safe to show to the user."""


@cache
def _client() -> anthropic.Anthropic:
    if not settings.anthropic_api_key:
        raise ClaudeError("No Claude API key. Add ANTHROPIC_API_KEY to server/.env.")
    return anthropic.Anthropic(
        api_key=settings.anthropic_api_key,
        timeout=settings.claude_timeout_sec,
        max_retries=2,  # the SDK tries again by itself on busy or network errors
    )


def _friendly(error: anthropic.APIError) -> ClaudeError:
    """Turn an SDK error into a short message for the app."""
    if isinstance(error, anthropic.APITimeoutError):
        seconds = int(settings.claude_timeout_sec)
        return ClaudeError(f"Claude took too long to answer (over {seconds} s).")
    if isinstance(error, anthropic.APIConnectionError):
        return ClaudeError("Cannot reach Claude. Check the Mac's internet connection.")
    if isinstance(
        error, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)
    ):
        return ClaudeError(
            "Claude did not accept the API key. Check ANTHROPIC_API_KEY in server/.env."
        )
    if isinstance(error, anthropic.RateLimitError):
        return ClaudeError("Claude is busy (rate limit). Try again in a minute.")
    if isinstance(error, anthropic.APIStatusError):
        # A 400 says what is wrong, like "credit balance is too low". It never has our text.
        detail = f": {error.message}" if error.status_code == 400 else ""
        return ClaudeError(f"Claude gave an error (status {error.status_code}){detail}")
    return ClaudeError("Claude gave an error.")


def _log_usage(job: str, message) -> None:
    """Log the model and token counts only. Never the text."""
    usage = message.usage
    log.info(
        "Claude %s (%s): %s tokens in, %s tokens out",
        job,
        message.model,
        usage.input_tokens,
        usage.output_tokens,
    )


def _text_of(message) -> str:
    """The answer text. Thinking blocks and other blocks are skipped."""
    if message.stop_reason == "refusal":
        raise ClaudeError("Claude would not answer this request.")
    text = "".join(block.text for block in message.content if block.type == "text")
    if not text.strip():
        raise ClaudeError("Claude gave an empty answer.")
    if message.stop_reason == "max_tokens":
        raise ClaudeError("Claude's answer was too long and got cut off.")
    return text.strip()


def explain_stream(prompt: str) -> Iterator[str]:
    """Explain with the fast model (Haiku). Give back the answer in pieces as it is written.

    No thinking and low effort: Explain must be fast, and the job is easy.
    """
    got_text = False
    try:
        with _client().messages.stream(
            model=settings.claude_explain_model,
            max_tokens=EXPLAIN_MAX_TOKENS,
            thinking={"type": "disabled"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for piece in stream.text_stream:
                if piece:
                    got_text = True
                    yield piece
            message = stream.get_final_message()
    except anthropic.APIError as error:
        raise _friendly(error) from error
    _log_usage("explain", message)
    if message.stop_reason == "refusal":
        raise ClaudeError("Claude would not answer this request.")
    if not got_text:
        raise ClaudeError("Claude gave an empty answer.")


def explain(prompt: str) -> str:
    """Explain with the fast model. The whole answer at once."""
    return "".join(explain_stream(prompt)).strip()


def _ask_big_model(job: str, prompt: str, output_config: dict | None = None) -> str:
    """One call to the big model (Opus) for the summary or the words.

    Streaming, so a long meeting never hits a time limit. Opus always thinks
    a little first (effort "medium" by default); that makes the summary better.
    """
    extra = {"output_config": output_config} if output_config else {}
    try:
        with _client().beta.messages.stream(
            model=settings.claude_summary_model,
            max_tokens=SUMMARY_MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
            **extra,
        ) as stream:
            message = stream.get_final_message()
    except anthropic.APIError as error:
        raise _friendly(error) from error
    _log_usage(job, message)
    return _text_of(message)


def summarize(prompt: str) -> str:
    return _ask_big_model("summary", prompt)


def extract_words(prompt: str) -> str:
    """The word list as JSON text, always in the WORDS_SCHEMA shape."""
    answer = _ask_big_model(
        "words",
        prompt,
        {"format": {"type": "json_schema", "schema": WORDS_SCHEMA}},
    )
    json.loads(answer)  # the schema makes this safe; a bad answer raises ValueError
    return answer


def check() -> None:
    """Raise ClaudeError if the key is missing or wrong. Asks Claude about a model (free)."""
    try:
        _client().models.retrieve(settings.claude_explain_model)
    except anthropic.APIError as error:
        raise _friendly(error) from error
