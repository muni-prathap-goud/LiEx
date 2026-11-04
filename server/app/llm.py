"""Talk to Ollama, which runs on this Mac. No cloud AI.

We never print the sentence or the answer, to keep meetings private.
"""

import httpx

from app.config import settings
from app.prompts import build_explain_prompt

# Low temperature = calmer, more steady answers.
TEMPERATURE = 0.3


class LLMError(RuntimeError):
    """Ollama is off, the model is missing, or the answer was bad."""


def _make_client() -> httpx.Client:
    return httpx.Client(
        base_url=settings.ollama_url, timeout=settings.ollama_timeout_sec
    )


def _not_pulled_message() -> str:
    model = settings.ollama_model
    return f"Model {model} is not downloaded. Run: ollama pull {model}"


def _not_running_message() -> str:
    return "Ollama is not running. Start it with: brew services start ollama"


def generate(prompt: str, client: httpx.Client | None = None) -> str:
    """Send one prompt to Ollama and return the answer text."""
    client = client or _make_client()
    body = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": settings.ollama_keep_alive,
        "options": {"temperature": TEMPERATURE},
    }
    try:
        response = client.post("/api/generate", json=body)
    except httpx.ConnectError as error:
        raise LLMError(_not_running_message()) from error
    except httpx.TimeoutException as error:
        seconds = int(settings.ollama_timeout_sec)
        raise LLMError(f"Ollama took too long to answer (over {seconds} s).") from error

    if response.status_code == 404:
        raise LLMError(_not_pulled_message())
    if response.status_code != 200:
        raise LLMError(f"Ollama gave an error (status {response.status_code}).")

    answer = response.json().get("response", "").strip()
    if not answer:
        raise LLMError("Ollama gave an empty answer.")
    return answer


def explain(
    text: str, context_lines: list[str], client: httpx.Client | None = None
) -> str:
    """Explain one sentence in simple English."""
    return generate(build_explain_prompt(text, context_lines), client)


def check_ollama(client: httpx.Client | None = None) -> None:
    """Raise LLMError if Ollama is off or the model is not downloaded."""
    client = client or _make_client()
    try:
        response = client.get("/api/tags")
    except (httpx.ConnectError, httpx.TimeoutException) as error:
        raise LLMError(_not_running_message()) from error

    names = {m.get("name") for m in response.json().get("models", [])}
    model = settings.ollama_model
    if model not in names and f"{model}:latest" not in names:
        raise LLMError(_not_pulled_message())
