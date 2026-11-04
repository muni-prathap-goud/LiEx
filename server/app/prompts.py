"""All prompt text in one place. Simple English, short sentences."""

EXPLAIN_PROMPT = """You help a non-native English speaker understand what someone said. \
Explain the sentence below in simple English. Use short sentences and common words.

Format:
Meaning: one or two sentences.
Tricky words: any idiom, slang or hard word, with a plain meaning (skip if none).
Example: one short example of the same phrase used another way.

Sentence: "{text}"
Context (the last {count} lines just before it): "{context}"
"""


def build_explain_prompt(text: str, context_lines: list[str]) -> str:
    """Fill the Explain prompt with the sentence and the lines before it."""
    context = " ".join(line.strip() for line in context_lines) or "(none)"
    return EXPLAIN_PROMPT.format(
        text=text.strip(), count=len(context_lines), context=context
    )
