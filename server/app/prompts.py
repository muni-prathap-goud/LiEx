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

EXPLAIN_TURN_PROMPT = """You help a non-native English speaker understand what one person \
said in a meeting. Below is everything {speaker} said in one turn, from when they started \
until the next person spoke. Explain it in simple English. \
Use short sentences and common words.

Format (use these three labels, in this order):
In short: two or three sentences about what {speaker} said.
Main point: one sentence. What {speaker} wants, asks or decided.
Tricky phrases:
- <phrase>: <plain meaning>
One line for each idiom, slang or hard word {speaker} used, at most 5. \
Write the phrase as it was said. If there are none, write "None."

What {speaker} said: "{text}"
Context (the last {count} lines just before it): "{context}"
"""


# ---------- Summary ----------
# A meeting that fits in one chunk: one call (SUMMARY_PROMPT). Ollama reads the real lines.
# A longer meeting: each chunk first (SUMMARY_CHUNK_PROMPT), then combine them
# (SUMMARY_COMBINE_PROMPT). Both final prompts use the same rules and format.

SUMMARY_CHUNK_PROMPT = """Summarize this part of a meeting. Group the points by topic. \
Give each topic a short name. Write as many points as the content needs: \
a small topic gets one point. Keep decisions, deadlines, names, tasks and results \
(what worked, what did not, what is down or broken). A task is anything someone will do, \
must do, or has sent someone to do. Cover the whole part, also the end. \
Only write what was said. Do not guess. Simple English. Short sentences.

Format (one block for EACH topic):
**<first topic name>**
- <point>

**<next topic name>**
- <point>

Part of the meeting:
\"\"\"
{chunk_text}
\"\"\"
"""

SUMMARY_RULES = """Rules:
- Group the points by topic. Give each topic a short name. \
If they talked about one thing, write one topic. \
Do not split one subject into many topics. \
A small topic counts too, even if it is only one or two lines.
- Cover the whole meeting, from the first line to the last. \
Topics near the end count as much as topics at the start.
- Skip small talk: greetings, "let's start", "thanks", "I'm done". It is not a topic.
- A decision is anything they agreed on: a new date, a plan, a choice, \
or "not now, later".
- A task (To do) is anything someone will do, must do, or has sent someone to do. \
For example: "I'll look into it", "we will test it tomorrow", \
"I'll send someone to fix it", "check it again tomorrow". Put every one of them in To do.
- Put ALL decisions in the one Decisions block and ALL tasks in the one To do block, \
at the end. Never put a To do or Decisions block between topics.
- A topic is a subject they talked about: a site, a problem, a plan. \
A name that is only mentioned is not a topic.
- Write as many points as the content needs. A small topic gets one point. \
Write each point in your own short words (at most 15 words). \
Never copy a line. Do not retell every line. Do not add filler.
- Keep results: what worked, what did not, what is down or broken, \
and any numbers, dates and times.
- If something changed later in the meeting, give the final result.
- Only write what was said. Do not guess. Do not invent names, decisions or tasks.
- Simple English. Short sentences. Common words.

Use exactly this format. No title. No other sections.
Write one block for EACH topic, in the order they were talked about.

**<first topic name>**
- <point>

**<next topic name>**
- <point>

**Decisions**
- <decision> (write "None." if there are none)

**To do**
- <task> (<person>, <when>) (leave out the person or time if not said; \
write "None." if there are none)
"""

SUMMARY_STARRED_FORMAT = """
**Starred lines**
- <the starred line, and in a few words why it matters>
"""

SUMMARY_PROMPT = """You summarize a meeting for a non-native English speaker.

{rules}
Meeting lines (in time order):
\"\"\"
{meeting_text}
\"\"\"
{starred_block}"""

SUMMARY_COMBINE_PROMPT = """You summarize a meeting for a non-native English speaker. \
Below are small summaries of the parts of one meeting, in time order. \
Combine them into one final summary. If the same topic is in more than one part, \
join it into one topic.

{rules}
Small summaries:
\"\"\"
{per_chunk_summaries}
\"\"\"
{starred_block}"""


def _starred(starred_lines: list[str]) -> tuple[str, str]:
    """The format part and the input part for starred lines. Empty if none."""
    if not starred_lines:
        return "", ""
    listed = "\n".join(f"- {line.strip()}" for line in starred_lines)
    block = f"\nStarred lines (the user marked these as important):\n{listed}\n"
    return SUMMARY_STARRED_FORMAT, block


def build_chunk_prompt(chunk_text: str) -> str:
    """Long meetings, step 1: one part of the meeting."""
    return SUMMARY_CHUNK_PROMPT.format(chunk_text=chunk_text.strip())


def build_summary_prompt(meeting_text: str, starred_lines: list[str]) -> str:
    """A meeting that fits in one chunk: summarize the real lines in one step."""
    starred_format, starred_block = _starred(starred_lines)
    return SUMMARY_PROMPT.format(
        rules=SUMMARY_RULES + starred_format,
        meeting_text=meeting_text.strip(),
        starred_block=starred_block,
    )


def build_combine_prompt(chunk_summaries: list[str], starred_lines: list[str]) -> str:
    """Long meetings, step 2: join the small summaries into one."""
    starred_format, starred_block = _starred(starred_lines)
    parts = "\n\n".join(
        f"Part {i}:\n{text.strip()}" for i, text in enumerate(chunk_summaries, start=1)
    )
    return SUMMARY_COMBINE_PROMPT.format(
        rules=SUMMARY_RULES + starred_format,
        per_chunk_summaries=parts,
        starred_block=starred_block,
    )


# ---------- Words ----------
# The model must answer this prompt in JSON (Ollama: JSON mode; Claude: a fixed JSON shape).

WORDS_PROMPT = """You help a non-native English speaker learn English from a meeting.
Find idioms, slang, phrasal verbs and less common words in the text below.
Only pick words that are really in the text. Copy them as they were said.
Only pick real English words and phrases that a normal dictionary has.
Do not pick parts of sentences. A phrase has at most 5 words.
Skip all names: people, companies, places, products, brands and short forms
(like "ABC" or "PRs"). Skip work and tech terms that only people in one job use.
Skip easy everyday words (like "really good" or "right now"),
and filler words like "um", "like" or "you know".
If a part of the text does not make sense, skip it.
It is fine to find nothing.

For each one, give:
- phrase: the words as they were said in the text
- meaning: a plain meaning in simple English, in one short sentence
- example: one short new sentence that uses the phrase

At most {max_items} items. If there are none, give an empty list.
Return JSON only, in this shape:
{{"words": [{{"phrase": "...", "meaning": "...", "example": "..."}}]}}

Text:
\"\"\"
{text}
\"\"\"
"""


WORDS_CHECK_PROMPT = """A learner of English saved these words and phrases from a meeting. \
Check each one. Answer yes only if ALL of these are true:
- It is a real English idiom, phrasal verb, slang or word that a normal dictionary has.
- It is not a name of a person, company, place, product or team.
- It is not a short form or a job-only tech term.
- It makes sense as English (speech-to-text can make wrong words).

Return JSON only, in this shape:
{{"answers": [{{"phrase": "...", "keep": true}}]}}

Phrases:
{phrases}
"""


def build_words_check_prompt(phrases: list[str]) -> str:
    """Second step for words: a yes/no check for each phrase."""
    listed = "\n".join(f"- {p}" for p in phrases)
    return WORDS_CHECK_PROMPT.format(phrases=listed)


def build_words_prompt(text: str, max_items: int) -> str:
    """Find words and phrases to learn in one part of the meeting."""
    return WORDS_PROMPT.format(text=text.strip(), max_items=max_items)


def build_explain_prompt(text: str, context_lines: list[str]) -> str:
    """Fill the Explain prompt with the sentence and the lines before it."""
    context = " ".join(line.strip() for line in context_lines) or "(none)"
    return EXPLAIN_PROMPT.format(
        text=text.strip(), count=len(context_lines), context=context
    )


def build_explain_turn_prompt(
    text: str, speaker: str | None, context_lines: list[str]
) -> str:
    """Fill the turn prompt: everything one person said in a row, and the lines before it."""
    context = " ".join(line.strip() for line in context_lines) or "(none)"
    return EXPLAIN_TURN_PROMPT.format(
        text=text.strip(),
        speaker=(speaker or "").strip() or "the speaker",
        count=len(context_lines),
        context=context,
    )
