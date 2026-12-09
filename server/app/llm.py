"""The language model jobs: explain, summary, words.

LLM_PROVIDER in .env picks who does them:
- claude: Claude in the cloud (app/claude.py). Haiku explains, Opus writes the summary and words.
- ollama: Ollama on this Mac (the code in this file). Nothing leaves the Mac.

We never print the sentence or the answer, to keep meetings private.
"""

import json
from collections.abc import Iterator

import httpx

from app import claude
from app.config import settings
from app.prompts import (
    build_chunk_prompt,
    build_combine_prompt,
    build_explain_prompt,
    build_explain_turn_prompt,
    build_summary_prompt,
    build_words_check_prompt,
    build_words_prompt,
)

# Low temperature = calmer, more steady answers.
TEMPERATURE = 0.3

# Model families that can "think" (write hidden reasoning first). We turn that
# off: it adds many seconds before the answer and the jobs here do not need it.
THINKING_FAMILIES = ("qwen3", "gemma4")


def _body(prompt: str, temperature: float) -> dict:
    """The common part of every Ollama request."""
    body = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": settings.ollama_keep_alive,
        "options": {"temperature": temperature},
    }
    if settings.ollama_model.lower().startswith(THINKING_FAMILIES):
        body["think"] = False
    return body


# Summaries use 0: the same lines always give the same summary.
# In tests (2026-11-05), 0 also split topics less and kept the right result.
SUMMARY_TEMPERATURE = 0.0


class LLMError(RuntimeError):
    """Ollama or Claude could not answer, or the answer was bad."""


def uses_claude() -> bool:
    return settings.llm_provider == "claude"


def engine_name() -> str:
    """Which language model does the jobs. Shown by /health."""
    if uses_claude():
        return (
            f"Claude ({settings.claude_explain_model}, {settings.claude_summary_model})"
        )
    return f"Ollama ({settings.ollama_model})"


def _from_claude(job, *args):
    """Run one Claude job. Its errors become LLMError, like Ollama's."""
    try:
        return job(*args)
    except claude.ClaudeError as error:
        raise LLMError(str(error)) from error


def _make_client() -> httpx.Client:
    return httpx.Client(
        base_url=settings.ollama_url, timeout=settings.ollama_timeout_sec
    )


def _not_pulled_message() -> str:
    model = settings.ollama_model
    return f"Model {model} is not downloaded. Run: ollama pull {model}"


def _not_running_message() -> str:
    return "Ollama is not running. Start it with: brew services start ollama"


def generate(
    prompt: str,
    client: httpx.Client | None = None,
    temperature: float = TEMPERATURE,
    json_mode: bool = False,
) -> str:
    """Send one prompt to Ollama and return the answer text.

    json_mode: Ollama must answer with valid JSON.
    """
    client = client or _make_client()
    body = _body(prompt, temperature)
    if json_mode:
        body["format"] = "json"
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
    if uses_claude():
        return _from_claude(claude.explain, build_explain_prompt(text, context_lines))
    return generate(build_explain_prompt(text, context_lines), client)


def generate_stream(prompt: str, client: httpx.Client | None = None) -> Iterator[str]:
    """Send one prompt to Ollama. Give back the answer in small pieces, as it is written.

    The first piece comes in under 1 s when the model is loaded,
    so the user can start reading early.
    """
    client = client or _make_client()
    body = _body(prompt, TEMPERATURE) | {"stream": True}
    got_text = False
    try:
        with client.stream("POST", "/api/generate", json=body) as response:
            if response.status_code == 404:
                raise LLMError(_not_pulled_message())
            if response.status_code != 200:
                raise LLMError(f"Ollama gave an error (status {response.status_code}).")
            # Ollama sends one JSON object per line: {"response": "piece", "done": false}
            for line in response.iter_lines():
                if not line.strip():
                    continue
                piece = json.loads(line).get("response", "")
                if piece:
                    got_text = True
                    yield piece
    except httpx.ConnectError as error:
        raise LLMError(_not_running_message()) from error
    except httpx.TimeoutException as error:
        seconds = int(settings.ollama_timeout_sec)
        raise LLMError(f"Ollama took too long to answer (over {seconds} s).") from error
    if not got_text:
        raise LLMError("Ollama gave an empty answer.")


def explain_stream(
    text: str, context_lines: list[str], client: httpx.Client | None = None
) -> Iterator[str]:
    """Explain one sentence in simple English, in pieces as they are written."""
    if uses_claude():
        return _claude_stream(build_explain_prompt(text, context_lines))
    return generate_stream(build_explain_prompt(text, context_lines), client)


def explain_turn_stream(
    text: str,
    speaker: str | None,
    context_lines: list[str],
    client: httpx.Client | None = None,
) -> Iterator[str]:
    """Explain everything one person said in a row, in pieces as they are written."""
    prompt = build_explain_turn_prompt(text, speaker, context_lines)
    if uses_claude():
        return _claude_stream(prompt)
    return generate_stream(prompt, client)


def _claude_stream(prompt: str) -> Iterator[str]:
    try:
        yield from claude.explain_stream(prompt)
    except claude.ClaudeError as error:
        raise LLMError(str(error)) from error


def split_into_chunks(lines: list[str], max_words: int) -> list[str]:
    """Group lines into chunks of about max_words words. A line is never cut.

    A single line longer than max_words gets a chunk of its own.
    """
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for line in lines:
        words = len(line.split())
        if current and count + words > max_words:
            chunks.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += words
    if current:
        chunks.append("\n".join(current))
    return chunks


def summarize(
    lines: list[str], starred_lines: list[str], client: httpx.Client | None = None
) -> str:
    """Make the end-of-session summary in two steps.

    If the meeting fits in one chunk (~SUMMARY_CHUNK_WORDS words), one call is enough:
    Ollama reads the real lines, so no detail is lost.
    Else, step 1: summarize each chunk. Step 2: combine the small summaries.
    Small steps work better for an 8B model than one very long prompt.

    Claude reads the whole meeting in one call: it can read very long text
    (about 1 million tokens, many hours of meeting), so no chunks are needed.
    """
    if uses_claude():
        prompt = build_summary_prompt("\n".join(lines), starred_lines)
        return drop_extra_none(_from_claude(claude.summarize, prompt))
    client = client or _make_client()
    chunks = split_into_chunks(lines, settings.summary_chunk_words)
    if len(chunks) == 1:
        prompt = build_summary_prompt(chunks[0], starred_lines)
        return drop_extra_none(generate(prompt, client, SUMMARY_TEMPERATURE))
    small = [
        generate(build_chunk_prompt(chunk), client, SUMMARY_TEMPERATURE)
        for chunk in chunks
    ]
    prompt = build_combine_prompt(small, starred_lines)
    return drop_extra_none(generate(prompt, client, SUMMARY_TEMPERATURE))


def drop_extra_none(summary: str) -> str:
    """Remove a "None." point from a section that also has real points.

    The model sometimes writes both: "- Order the new chairs." and "- None."
    A section with only "None." keeps it. A section starts at a **bold** line.
    """
    sections: list[list[str]] = [[]]
    for line in summary.strip().split("\n"):
        if line.strip().startswith("**"):
            sections.append([])
        sections[-1].append(line)

    def is_point(line: str) -> bool:
        return line.lstrip().startswith(
            ("-", "*", "•")
        ) and not line.strip().startswith("**")

    def is_none(line: str) -> bool:
        return is_point(line) and line.lstrip("-*• ").strip().lower() == "none."

    out = []
    for lines in sections:
        if any(is_none(x) for x in lines) and any(
            is_point(x) and not is_none(x) for x in lines
        ):
            lines = [x for x in lines if not is_none(x)]
        out += lines
    return "\n".join(out)


# ---------- Words ----------


def _clean(word: str) -> str:
    return "".join(c for c in word.lower() if c.isalnum())


def _same_word(a: str, b: str) -> bool:
    """True for small changes only: "touched" = "touch", "circling" = "circle".

    Not "ballpark" = "ball": the first 4 letters match, but it is another word.
    """
    if a == b:
        return True
    if len(a) < 4 or len(b) < 4:
        return False  # short words must be the same
    return a[:4] == b[:4] and abs(len(a) - len(b)) <= 3


def _was_said(phrase: str, lines: list[list[str]]) -> bool:
    """True if the words of the phrase come in a row in one line of the meeting.

    This drops words the model made up (or copied from the prompt), but allows
    small changes like "touched base" for "touch base".
    """
    words = [w for w in map(_clean, phrase.split()) if w]
    if not words:
        return False
    for line in lines:
        for start in range(len(line) - len(words) + 1):
            if all(_same_word(w, line[start + i]) for i, w in enumerate(words)):
                return True
    return False


# Longer "phrases" are parts of sentences, not idioms.
MAX_PHRASE_WORDS = 5


def parse_words(answer: str) -> list[dict]:
    """Read the JSON answer. Raise ValueError if the shape is wrong.

    Accepts {"words": [...]} or a plain list. {} means "nothing found".
    Items without a phrase or a meaning are skipped.
    """
    data = json.loads(answer)
    if isinstance(data, dict):
        items = [] if data == {} else data.get("words")
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("No list of words in the answer.")  # noqa: TRY004 - same as bad JSON
    words = []
    for item in items:
        if not isinstance(item, dict):
            continue
        phrase = str(item.get("phrase") or "").strip()
        meaning = str(item.get("meaning") or "").strip()
        example = str(item.get("example") or "").strip() or None
        if phrase and meaning:
            words.append({"phrase": phrase, "meaning": meaning, "example": example})
    return words


def _words_for_chunk(chunk: str, client: httpx.Client) -> list[dict]:
    """Ask once. If the JSON is bad, ask one more time."""
    prompt = build_words_prompt(chunk, settings.words_max)
    for _ in range(2):
        answer = generate(prompt, client, SUMMARY_TEMPERATURE, json_mode=True)
        try:
            return parse_words(answer)
        except ValueError:  # json.JSONDecodeError is a ValueError too
            continue
    raise LLMError("Ollama gave a word list that is not valid JSON, two times.")


def _looks_like_a_name(phrase: str, lines: list[str]) -> bool:
    """True if a word of the phrase is a name or a short form in the meeting text.

    "ABC", "PRs", "XYZ": more than one capital letter. "Acme", "Zentek": a capital
    letter in the middle of a sentence. (At the start of a sentence a capital is normal.)
    """
    words = {_clean(w) for w in phrase.split()}
    for line in lines:
        tokens = line.split()
        for i, token in enumerate(tokens):
            letters = "".join(c for c in token if c.isalpha())
            if not letters or _clean(token) not in words:
                continue
            starts_sentence = i == 0 or tokens[i - 1][-1:] in ".?!"
            if sum(c.isupper() for c in letters) > 1:
                return True
            if letters[0].isupper() and not starts_sentence and letters.lower() != "i":
                return True
    return False


def _check_words(words: list[dict], client: httpx.Client) -> list[dict]:
    """Ask the model yes/no for each phrase. Keep only the yes ones.

    A yes/no answer is easier for a small model than following "skip names"
    while it writes. If the answer is not clear, the words are kept.
    """
    if not words:
        return words
    prompt = build_words_check_prompt([w["phrase"] for w in words])
    answer = generate(prompt, client, SUMMARY_TEMPERATURE, json_mode=True)
    try:
        data = json.loads(answer)
        items = data.get("answers") if isinstance(data, dict) else None
        drop = {
            str(item.get("phrase", "")).strip().lower()
            for item in items or []
            if isinstance(item, dict) and item.get("keep") is False
        }
    except (ValueError, AttributeError):
        return words
    return [w for w in words if w["phrase"].lower() not in drop]


def extract_words(lines: list[str], client: httpx.Client | None = None) -> list[dict]:
    """Find words and phrases to learn. At most WORDS_MAX, no repeats.

    Long meetings are done in chunks, like the summary. Then checks in code
    (really said, not a name) and one yes/no check by the model.

    Claude reads the whole meeting in one call and must answer in the right
    JSON shape. The yes/no check is skipped: it was for a small model.
    """
    if uses_claude():
        groups = [_claude_words("\n".join(lines))] if lines else []
    else:
        client = client or _make_client()
        chunks = split_into_chunks(lines, settings.summary_chunk_words)
        groups = (_words_for_chunk(chunk, client) for chunk in chunks)
    said = [[w for w in map(_clean, line.split()) if w] for line in lines]
    found: list[dict] = []
    seen: set[str] = set()
    for group in groups:
        for word in group:
            key = word["phrase"].lower()
            too_long = len(word["phrase"].split()) > MAX_PHRASE_WORDS
            if (
                key in seen
                or too_long
                or not _was_said(word["phrase"], said)
                or _looks_like_a_name(word["phrase"], lines)
            ):
                continue
            seen.add(key)
            found.append(word)
    if not uses_claude():
        found = _check_words(found, client)
    return found[: settings.words_max]


def _claude_words(text: str) -> list[dict]:
    prompt = build_words_prompt(text, settings.words_max)
    answer = _from_claude(claude.extract_words, prompt)
    try:
        return parse_words(answer)
    except ValueError as error:
        raise LLMError("Claude gave a word list that is not valid JSON.") from error


def warm_up(client: httpx.Client | None = None) -> None:
    """Load the model into memory now, so the next Explain is fast.

    A request with no prompt only loads the model. It does not write anything.
    It also restarts Ollama's keep-alive timer (OLLAMA_KEEP_ALIVE).
    Errors are ignored: this is only to save time.
    Claude needs no warm-up, so nothing is sent then.
    """
    if uses_claude():
        return
    client = client or _make_client()
    body = {"model": settings.ollama_model, "keep_alive": settings.ollama_keep_alive}
    try:
        client.post("/api/generate", json=body)
    except httpx.HTTPError:
        pass


def check_llm() -> None:
    """Raise LLMError if the language model is not ready (for /health)."""
    if uses_claude():
        _from_claude(claude.check)
    else:
        check_ollama()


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
