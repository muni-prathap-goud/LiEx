# LiEx — Listen and Explain

A personal tool that listens to a conversation, shows the words live, and explains any line in simple English when I ask. It runs on my own Mac Mini. Audio never leaves my devices. The only cloud AI is Claude, for the text jobs (explain, summary, words), and it can be switched off (decision #23).

I am the only user. I am a non-native English speaker. **Main use case: team meetings.** I want to not miss anything, and understand what was said in simple English. Explanations must be short, plain and easy to read.

## Hard rules

- **Local audio, one cloud AI for text.** Speech-to-text and who-is-speaking run on the Mac Mini. Audio never goes to any cloud service.
  - The language jobs (explain, summary, words) go to **Claude** (Anthropic API) when `LLM_PROVIDER=claude` (decision #23). Only text is sent: the line with a few lines before it, or the lines of one meeting. `LLM_PROVIDER=ollama` keeps everything on the Mac.
  - Never call any other hosted AI API (OpenAI, Google, …). Do not send more to Claude than the job needs.
  - The API key lives only in `server/.env` (and later in the iPhone Keychain). Never in git, never in logs.
  - One exception (decision #17): the Live screen on the iPhone shows text from Apple's speech engine (SpeechAnalyzer, iOS 26+), which always runs **on the phone**. This text is never saved. The saved lines still come from Whisper on the Mac.
- **No public internet exposure.** The phone reaches the Mac only through Tailscale (Serve, never Funnel). Bind servers to localhost or the Tailscale interface, not 0.0.0.0.
- **Recordings are private.** Store data only in the local Postgres database on this Mac. Never use a cloud database (no Supabase cloud, no hosted Postgres). Do not log transcript text to the console in production mode.
- **Consent.** The app must show a clear "Recording" state while listening. Never record in the background without me starting it.
- **Keep it simple.** Prefer fewer dependencies and plain code. Ask before adding a new framework.
- **I build it, you help.** Work in small steps. Explain what each change does before writing large amounts of code. After each phase, stop and let me test.
- **Simple English everywhere.** Comments, docs, UI labels, LLM prompts: short sentences, common words, no idioms.

## What it does

1. I tap **Listen** on my iPhone.
2. The phone streams audio to the Mac Mini.
3. The Mac turns speech into text and sends lines back. The phone shows them live (1–3 second delay is fine).
4. I tap any line → **Explain** → I get a simple-English explanation: meaning, any idiom or slang, one example.
5. During the meeting I can **star** important lines and **tag who was speaking** on a line (by hand).
6. I tap **Stop** → the session is saved with a chunked summary (works for long meetings), a To-Do list, and a list of new words/phrases.
7. Later I can search old sessions or ask questions about them through MCP tools.

## Architecture

```
iPhone app (SwiftUI)
   │  audio chunks over WebSocket      HTTP / MCP calls
   ▼                                    ▼
Tailscale private network (Serve)
   ▼
Mac Mini
   └─ server/ (Python 3.11+, FastAPI)
        ├─ stt.py        Parakeet (or Whisper) → speech to text
        ├─ llm.py        explain, summarize, extract words → Claude (claude.py) or Ollama
        ├─ db.py         PostgreSQL      → sessions, lines, explanations, words
        ├─ api.py        REST + WebSocket endpoints
        └─ mcp_server.py MCP server exposing the tools below
```

## Tech stack

| Part | Choice | Notes |
|---|---|---|
| Mac hardware | Mac Mini, Apple M4, 16 GB RAM | |
| Server | Python 3.11+, FastAPI, uvicorn | |
| Speech to text | **Parakeet TDT 0.6B v2** via `parakeet-mlx` (Apple MLX, on the graphics chip). Fallback: faster-whisper `small.en` on the CPU (`STT_ENGINE=whisper`). | Word-level timestamps from both. Parakeet: beam search (`STT_BEAM`, 4) with the names in `WHISPER_WORDS` boosted (`STT_BOOST`, 3.0). `WHISPER_OFFLINE=true`: only the model files already on the Mac are used (Parakeet lives in the Hugging Face cache), so the server never goes to the internet. |
| Who is speaking | **Nemotron-3-Diarization** via PyTorch + Transformers (MPS). Fallback: sherpa-onnx voice prints (`SPEAKER_ENGINE=embeddings`). | See "Who is speaking" below. |
| Language model | **Claude** through the official `anthropic` SDK (`LLM_PROVIDER=claude`): **Haiku 5.5** (`claude-haiku-5-5`) explains, **Opus 5.5** (`claude-opus-5-5`) writes the summary and the words. Local option: Ollama with `gemma4:12b-it-qat` (7.4 GB; `llama3.1:8b` is lighter), `LLM_PROVIDER=ollama`. | Model names come from `.env`, not hard-coded. Claude: no `temperature` (new models refuse it); Explain has thinking off and effort `low`; Opus always thinks a little (effort `medium`) and has server-side fallback on (`fallbacks: "default"`) if it refuses. Ollama: thinking turned off (`think: false`) for Qwen3/Gemma 4. |
| Database | PostgreSQL 17 (Homebrew), driver `psycopg` 3 | Runs on the Mac, listens on `127.0.0.1` only. Databases: `listen` (real) and `listen_test` (tests). |
| MCP | Official MCP Python SDK (`mcp`), streamable HTTP transport | |
| iPhone app | SwiftUI, AVAudioEngine → raw 16 kHz PCM, URLSessionWebSocketTask | iOS 17+ |
| Web test page | Browser mic via AudioWorklet → raw 16 kHz PCM (same shape as iOS) | Phase 2 only |
| Network | Tailscale Serve | HTTPS on the tailnet only |
| Run on boot | launchd plist | Mac Mini set to never sleep; FileVault on |
| Tests | pytest | Use short recorded `.wav` files in `tests/audio/`. DB tests use `listen_test`, never `listen`. |

## Folder layout

```
listen-and-explain/
├─ CLAUDE.md
├─ README.md
├─ server/
│  ├─ app/
│  │  ├─ main.py          FastAPI app, mounts routes
│  │  ├─ config.py        settings from .env (model names, paths, ports)
│  │  ├─ stt.py           Parakeet (or Whisper): audio → timed words → sentences
│  │  ├─ live.py          live audio cutter: buffer, VAD, 10 s max, look-back
│  │  ├─ llm.py           the language jobs; picks Claude or Ollama (LLM_PROVIDER)
│  │  ├─ claude.py        Claude client (Anthropic SDK): explain, summary, words, health
│  │  ├─ summary.py       end of session: make and save the summary (background job)
│  │  ├─ prompts.py       all prompt text in one place
│  │  ├─ db.py            Postgres schema and queries (the only file with SQL)
│  │  ├─ api.py           REST + WebSocket endpoints
│  │  ├─ sentence.py      timed words → sentences, with abbreviation list
│  │  ├─ export.py        one session → plain text (for Share)
│  │  ├─ speakers.py      who is speaking: voice prints, labels, meeting audio file
│  │  └─ mcp_server.py    MCP server
│  ├─ tools/
│  │  ├─ replay_speakers.py  re-run the speaker engine on kept recordings, compare
│  │  └─ replay_stt.py       re-run speech to text on kept recordings with other boost settings
│  ├─ tests/
│  │  ├─ audio/           short test recordings
│  │  └─ test_*.py
│  ├─ web_test/
│  │  ├─ index.html       browser test page
│  │  └─ pcm-worker.js    AudioWorklet that outputs raw 16 kHz PCM
│  ├─ models/           voice model for the fallback speaker engine (not in git)
│  ├─ requirements.txt
│  └─ .env.example
├─ ios/ListenExplain/     Xcode project (SwiftUI)
└─ ops/
   ├─ com.muni.listenexplain.plist          launchd service (python -m app.main)
   ├─ backup.sh                             daily pg_dump, keeps the newest 14
   ├─ com.muni.listenexplain.backup.plist   runs backup.sh every day at 3:00
   └─ README.md                             install, restart, logs, backup, restore
```

## Database

PostgreSQL 17, running on this Mac only (`127.0.0.1`).

```sql
CREATE TABLE sessions (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  title       TEXT,
  started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  ended_at    TIMESTAMPTZ,
  summary     TEXT,
  memory      TEXT,            -- empty in v1. v2 will use this for rolling summary.
  max_speakers INT             -- how many people talk (picked before Listen). NULL = not sure.
);

CREATE TABLE lines (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id  BIGINT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  start_sec   DOUBLE PRECISION NOT NULL,   -- offset from session start
  end_sec     DOUBLE PRECISION NOT NULL,
  text        TEXT NOT NULL,
  speaker     TEXT,                        -- "Speaker 1" (from the voice) or a name I typed
  starred     BOOLEAN NOT NULL DEFAULT false,
  speaker_live TEXT,                       -- the label the line got live; the after-Stop pass changes `speaker`, never this
  -- Search data. Postgres fills and updates this by itself. No triggers needed.
  search      TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX lines_session_idx ON lines (session_id, start_sec);
CREATE INDEX lines_search_idx  ON lines USING GIN (search);

CREATE TABLE explanations (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  line_id     BIGINT NOT NULL UNIQUE REFERENCES lines(id) ON DELETE CASCADE,
  explanation TEXT NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE words (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  session_id  BIGINT REFERENCES sessions(id) ON DELETE SET NULL,
  phrase      TEXT NOT NULL,
  meaning     TEXT NOT NULL,
  example     TEXT,
  last_shown  DATE,            -- the day it was last in "Words for today"
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

**Notes:**
- `explanations.line_id` is `UNIQUE`. One explanation per line, cached. If the user wants a different explanation later, we overwrite (or add a "style" column in v2).
- `memory` column on `sessions` is empty in v1. v2 will use it to store a rolling LLM summary updated every ~20 lines.
- `speaker` is filled by speaker detection (`speakers.py`): "Speaker 1", "Speaker 2", … A name I type ("John") is never changed by the code.
- `starred` is `false` by default. The user taps a star in the app. The end-of-session summary explicitly includes starred lines.
- Times are stored as `TIMESTAMPTZ` (with time zone). The app shows them in local time.
- Search uses Postgres full-text search: `search @@ websearch_to_tsquery('english', :query)`. It understands word forms ("meeting" finds "meetings").
- All SQL lives in `db.py`. No other file talks to the database.
- v2 option: add the `pgvector` extension for search by meaning (embeddings made locally by Ollama).

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/sessions` | Start a session → `{id}` |
| `POST` | `/sessions/{id}/stop` | End session. Answers at once; the chunked summary and words are made in the background. Safe to call again (tries again after a failure). |
| `GET` | `/sessions` | List sessions (newest first), with `line_count`, `starred_count`, `speaker_count`, and from the saved summary `gist` (first point of the first topic) and `todo_count` (both null before the summary). No new LLM call. For the Meetings tab. |
| `GET` | `/sessions/{id}` | Session with lines, summary, words, and `summary_status` (`none`, `working`, `done`, `failed`) + `summary_error` |
| `POST` | `/explain` | Body `{line_id}` or `{text}` → simple explanation (saved if `line_id`, returned from cache if already exists) |
| `POST` | `/explain/stream` | Same body as `/explain`. The answer comes in pieces while Ollama writes it (NDJSON: `{"type":"text","text":"…"}` many times, then `{"type":"done","line_id":…,"cached":…}`, or `{"type":"error","message":"…"}`). First words in under 1 s. Only full answers are saved. |
| `POST` | `/explain/turn/stream` | Body `{line_ids: [..]}` (saved lines of one turn) or `{text, speaker}` (the phone's live words). Explains everything one person said in a row: `In short`, `Main point`, `Tricky phrases`. Same NDJSON as `/explain/stream`. Lines must be from one session; the speaker comes from the lines if not sent. Not saved. |
| `POST` | `/explain_more` | Body `{line_id}`. Re-runs explain with 15 lines of context instead of 3. Overwrites the cached explanation. |
| `POST` | `/explain_more/stream` | Same as `/explain_more`, but the answer comes in pieces (same NDJSON as `/explain/stream`). The old answer is replaced only when the new one is complete. |
| `GET` | `/sessions/{id}/export` | The session as a plain `.txt` (summary, words, starred lines, all lines with time and speaker). For the Share button. |
| `GET` | `/words` | Saved words from all sessions, newest first. Optional `since` (a day like `2026-11-01`) and `limit`. For the Words tab. |
| `GET` | `/words/today` | A few words to learn today (`count`, default 5). Never-shown words first, then the ones shown longest ago. Same words all day (saved in `last_shown`). The same phrase from two meetings counts once. Each word also has `session_id` and `session_title` (for "Heard in …"). The phone keeps "I Know It" for the day only. |
| `POST` | `/lines/{id}/star` | Body `{starred: 0|1}`. Star or un-star a line. |
| `POST` | `/lines/{id}/speaker` | Body `{speaker: "John"}`. Tag who said a line. |
| `POST` | `/sessions/{id}/speakers/rename` | Body `{old: "Speaker 1", new: "John"}`. Renames that speaker on all lines of the session. While listening, new lines of that voice get the name too. |
| `POST` | `/transcribe` | Upload a `.wav` file → lines (used in Phase 1 and tests) |
| `WS` | `/listen/{session_id}` | Live audio in, text lines out |
| `GET` | `/health` | Checks speech to text, the language model (`llm`: Claude key works / Ollama model is there) and Postgres. Also names the engines (`stt_engine`, `llm_engine`). Still sends `ollama` (same as `llm`) for older app versions. |

### WebSocket format (`/listen/{session_id}`)

- **Client → server:** binary frames of raw audio, **16 kHz, mono, 16-bit PCM**, about 0.5 s per frame. Same format from iPhone and from browser (AudioWorklet). A text frame `{"type":"stop"}` ends the stream.
- **Client → server, optional:** `?speakers=3` on the URL = how many people talk. Never more speakers than that. Saved in `sessions.max_speakers`.
- **Server → client:** JSON text frames only:
  - `{"type":"line","id":123,"start":12.4,"end":15.1,"text":"...","speaker":"Speaker 1"}` (`speaker` is null if detection is off)
  - `{"type":"speaker","start":40.9,"end":42.4,"speaker":"Speaker 2"}`: a quick name while someone talks (about every 0.5 s, from the last 1.5 s). Known voices only, never a new speaker. The phone puts it on its own live words until the line comes.
  - `{"type":"error","message":"..."}`
- **No `partial` frames from the server.** (Live words come from the phone itself, see decision #17.) Whisper is not real-time. Partials would require running Whisper multiple times on the same audio and give text that keeps changing. We only send a line when it is final and saved.

### Server logic for live listening

1. Make quiet sound louder (`AutoLevel` in `live.py`): the loudest recent sound is brought up to 0.3 of full scale, at most `AUTO_LEVEL_MAX_GAIN` (30) times, falling slowly. Normal sound is not changed. Only the speech path sees this; the saved audio and the speaker model get the original sound.
2. Buffer incoming audio in memory.
3. Run **VAD** on the buffer. Silence threshold: ~300 ms.
4. When VAD finds silence after talking (or after 10 seconds of continuous speech), take that chunk.
5. Include a **0.5-second look-back** from before the chunk start, so Whisper has edge context.
   - After a cut at a pause, the look-back is only silence. Keep all words. (Whisper's time for the first word is often a little early. Dropping by time here would lose real words like "The".)
   - After a forced 10 s cut, the look-back is the end of the last chunk. Drop words whose middle is inside the look-back, so no word is saved twice.
   - A forced cut looks for the best point in the last 2 s: a 100 ms pause, or else the quietest 20 ms (the dip between two words). Never cut in the middle of a word if we can help it.
6. Send the chunk to the speech model (Parakeet; or Whisper) with word-level timestamps turned on. Whisper also gets:
   - **Context:** the last ~40 words said (`initial_prompt`). Helps topic, spelling and punctuation.
   - **Word list:** names and work words from `WHISPER_WORDS` in `.env`. Put them **inside the prompt text** ("Words: Priya, GTM. <context>"). Do **not** use Whisper's `hotwords` option: in a test, it made Whisper skip half of a chunk that started mid-speech.

   Drop made-up text:
   - VAD ignores speech shorter than `VAD_MIN_SPEECH_MS` (250 ms): coughs, clicks.
   - Drop Whisper segments with `no_speech_prob > 0.6` and `avg_logprob < -1.0` (Whisper's own "not speech" rule).
   - On chunks under 1.5 s, drop known noise phrases ("Thanks for watching!", "you", "Bye.", "um").
   - **Fix known mistakes:** after the words are grouped into sentences (step 7), `WORD_FIXES` in `.env` (like `Pria=Priya`) corrects the spellings the model keeps getting wrong. Whole words only, any case. `stt.clean_sentences()` does this for live lines, re-runs and `/transcribe`.
7. **Group the timed words into sentences** using `sentence.py`. Walk through the words one by one. A word ending in `. ? !` closes the sentence, unless it is a short form (`Mr.`, `Mrs.`, `U.S.A.`, `p.m.`, etc.). `3.5` is safe because the dot is inside the word. Drop the look-back words before grouping.
8. Each sentence gets `start_sec` from its first word and `end_sec` from its last word. No text matching is needed.
9. **Hold short or cut-off lines.** A line with fewer than 4 words, or with no end mark, is held. If more speech comes within `LINE_JOIN_WAIT_SEC` (2 s), run the model again on the held audio + the new chunk together, and let it decide if it is one sentence or two. If no speech comes, send the held line as it is. (Whisper adds a dot at the end of almost every chunk it hears alone, so joining by text does not work. Re-running on the joined audio does.) While a line is held, the cutter **hurries**: the next chunk is cut after 2.5 s of speech (`HELD_MAX_CHUNK_SEC`), not 10 s, so the join runs soon. Parakeet leaves cut-off sentences without an end mark (honest), so without the hurry a held line waited for the whole next chunk.
10. Save each sentence as its own `lines` row.
11. Send each line to the client as a `line` frame.
12. On WebSocket drop: server flushes the buffer and ends the chunk cleanly. Client reconnects.

## Prompts (in `prompts.py`)

**Explain**
> You help a non-native English speaker understand what someone said. Explain the sentence below in simple English. Use short sentences and common words.
>
> Format:
> Meaning: one or two sentences.
> Tricky words: any idiom, slang or hard word, with a plain meaning (skip if none).
> Example: one short example of the same phrase used another way.
>
> Sentence: "{text}"
> Context (the last 3 lines just before it): "{context}"

Config knob: `EXPLAIN_CONTEXT_LINES=3` in `.env`. The "Explain with more context" button sends 15 instead.

**Summarize — by topic**

The full prompt text is in `prompts.py`. Main ideas:

- **Short meeting** (fits in one ~1500-word chunk): **one step**. Ollama reads the real lines. (Two steps on a short meeting lost detail: in a test it missed "it's working".)
- **Long meeting:** step 1 summarizes each chunk by topic. Step 2 combines them and joins the same topic from different parts.
- **Format** (both final prompts): one bold block per topic (`**Topic name**` + points), then `**Decisions**`, `**To do**` (`task (person, when)`), and `**Starred lines**` (only if there are any). No title. No other sections.
- **The LLM decides** how many topics and points, from the content, not from the meeting length. A small topic gets one point. Do not split one subject into many topics.
- **Rules:** cover the whole meeting, also the end. Keep results (what worked, what did not, what is down, numbers, dates, times). If something changed later, give the final result. A decision is anything they agreed on (a new date, a plan, "not now, later"). A task is anything someone will do, must do, or sent someone to do ("I'll look into it", "I'll send someone to fix it", "check it again tomorrow"). All tasks in one To do block at the end. Points in its own short words (at most 15), never copied lines. A name only mentioned is not a topic. Only write what was said; write "None." if there really is nothing.
- First real work meeting: "never invent tasks" made the 8B model write "To do: None." for a meeting with 6 tasks, and it dropped the last third. Fixed with the task definition and "cover the whole meeting".
- Speaker names tagged by hand go in as `John: text`.
- Summaries use **temperature 0** (Explain keeps 0.3). Same lines → same summary. In tests it split topics less and kept the right result.
- **With Claude:** one call on the whole meeting, never chunks (Opus reads about 1 million tokens, many hours of meeting). No temperature (Claude refuses it). The extra "None." clean-up in code stays.

**Extract words**

The full prompt text is in `prompts.py`. Main ideas:

- Ollama runs in **JSON mode** (`"format": "json"`) at temperature 0. Shape: `{"words": [{"phrase": "...", "meaning": "...", "example": "..."}]}`. If the JSON is bad, ask once more; then fail with a clear message.
- Only real idioms, slang, phrasal verbs and less common words. Not parts of sentences, not easy words, not names, not filler. Skip text that does not make sense (Whisper mistakes).
- Checks in code: a phrase must really appear in the meeting, its words in a row in one line (small changes are fine: "touched base" = "touch base", but "ballpark" ≠ "ball"); not a name (a capital in the middle of a sentence, or a short form like "ABC"); at most 5 words; no repeats; max `WORDS_MAX` (15).
- Then one more yes/no call: "is this a real English idiom or word, not a name or a job-only term?" (a small model is better at yes/no than at "skip names" while it writes).
- The prompt has no example words: the model copied "ballpark" from it (found 2026-11-09).
- Long meetings use the same ~1500-word chunks as the summary.
- Speaker names are not sent (names are not words to learn).
- **With Claude:** one call on the whole meeting, and the answer must follow a fixed JSON shape (structured outputs), so there is no "ask again" step. The code checks stay. The yes/no call is skipped (it was for a small model).
- On Stop, words are made **first** and the summary **last**. A saved summary means both are done. Making words again replaces the old words of that session.

## Who is speaking (`speakers.py`)

- **Engine (default): `nemotron`** = NVIDIA Nemotron-3-Diarization (~100M params) through PyTorch + Transformers on the Mac's graphics chip (MPS). One model listens to the whole conversation and scores, every 10 ms, which of 8 speaker slots is talking. Slots are ordered by who spoke first (slot 0 = "Speaker 1"). Model files live in the Hugging Face cache (download once with `WHISPER_OFFLINE=false`). `SPEAKER_LATENCY` picks the live wait: 0.32 / 0.64 (default) / 1.04 s.
  - Live: each new line takes the slot that talks most during its time. Nobody scored → the speaker of the line before. The quick name is the slot that talked in the last 0.5 s. A reconnect jumps in time; `marks` map frames to session seconds.
  - After Stop: one streaming pass (1.04 s setting) over the saved audio, then one label per line. Typed names win (`_names_for`).
  - Measured (2026-11-09): 12/12 turns right on a 3-voice test, clean and with room noise; ~90 ms per 0.5 s of audio together with Parakeet; ~0.5 GB extra memory (PyTorch included).
- **Fallback engine: `embeddings`** = `sherpa-onnx` voice prints (no PyTorch). Voice model: `nemo_en_titanet_small.onnx` (38 MB) in `server/models/`, path in `SPEAKER_MODEL`. The notes below describe this engine. `SPEAKER_DETECT=false` turns speakers off.
- **Live:** each new line gets a voice print (~50 ms). It is compared with the voices of this session. Score ≥ `SPEAKER_THRESHOLD` (0.4) → the same "Speaker N". Else a new speaker. A line under 1 s ("Okay.") never makes a new speaker; it goes to the closest voice. No voice print (too short) → same as the line before.
- **Meeting audio** is saved while listening to `AUDIO_DIR/session-{id}.pcm` (raw 16-bit PCM, byte place = session time; folder 700, file 600). With `AUDIO_KEEP_DAYS=0` it is deleted right after the check after Stop. With `AUDIO_KEEP_DAYS=30` (test period from 2026-11-09) it stays 30 days, then the server deletes it (at startup and after each Stop). `KEEP_AUDIO=true` keeps everything forever (testing only). `tools/replay_speakers.py` re-runs the engine on the kept recordings and compares with the saved labels and with hand-typed names. Audio is 115 MB per hour; the backup does not include it.
- **How many people:** picked on the phone before Listen (`?speakers=N`). Live and after Stop, never more speakers than N: a new voice goes to the closest known one.
- **Quick names:** see the `speaker` frame in the WebSocket format. The name shows ~0.5–1 s after the words (the line takes 1–3 s).
- **After Stop** (first step of the background job, before words and summary): two passes over all lines with the saved audio. Pass 1 = the same steps as live, to learn each voice. Pass 2 = every line goes to the closest final voice (fixes early lines). Not `FastClustering`: on a real meeting it split one person into many groups. Then a speaker with less than 4 s of speech (`SMALL_SPEAKER_SEC`) joins the closest voice: it is almost always one person who sounded different for a moment. Names: a typed name wins if most lines of that voice have it; else "Speaker N" by who spoke first. Lines with a typed name are never changed.
- Tests (2026-11-05):
  - macOS voices: 12/12 turns right with 3 voices.
  - Real meeting video on the Mac speakers, phone across the room (very quiet sound): wespeaker + 0.5 gave 11 speakers and split the host into 9. titanet + 0.4 gave 7 speakers, the host 30/32 lines in one voice, other people kept apart. On this far, quiet sound one person's lines score only ~0.5 with each other, so the threshold must stay low.
  - Tune again with `KEEP_AUDIO=true` and a real recording if rooms differ.
- Phone: lines of the same speaker in a row are one turn: the name and time, then the words as one paragraph. Tap a sentence to explain it. Tap the name for a menu: "Explain everything … said", who said this, "Rename … everywhere". Speaker colors go by who spoke first, so the first 8 people never share a color.

## MCP tools (`mcp_server.py`)

| Tool | Input | Returns |
|---|---|---|
| `explain_text` | `text`, optional `context` | Simple explanation |
| `summarize_session` | `session_id` | Summary (creates and saves it if missing, chunked for long sessions) |
| `get_transcript` | `session_id` | All lines with times, speakers, star flag |
| `search_sessions` | `query`, optional `limit` | Matching lines with session title and time (Postgres full-text search) |
| `list_words` | optional `since` (date), `limit` | Saved words and phrases |

Tools are read-only except `summarize_session`, which writes the summary (and the word list, same job as Stop). No delete tool for now.

- Runs **inside the main server** at `http://127.0.0.1:8765/mcp` (same port, same Tailscale address, same launchd service). Stateless, JSON answers.
- Tools run in a thread, so a slow Ollama call never stops live listening.
- Host check (stops DNS-rebinding attacks): only localhost and the names in `MCP_ALLOWED_HOSTS` (the Mac's Tailscale name) may call it.
- **Local MCP apps only** (MCP Inspector, LM Studio). Not Claude Desktop or any cloud AI app: the tools return meeting text, and that would leave the Mac.

## Build phases

Finish each phase, test it, and wait for me before starting the next.

### Phase 1: basics on the Mac (no live audio yet)

- Project setup, config, `.env.example`, Postgres tables with the new columns and the search column.
- `stt.py`: transcribe a `.wav` file → chunks → sentences (with word timestamps).
- `sentence.py`: group timed words into sentences, with an abbreviation list.
- `llm.py`: call Ollama to explain one line.
- `POST /transcribe`, `POST /explain`, `GET /health`.
- **Done when:** I upload a test recording, get sentence-level lines back, explain one, and see everything saved in Postgres. pytest passes.

### Phase 2: live listening (browser test)

- `WS /listen/{session_id}` with buffering, VAD, 10-second max chunk, 0.5-second look-back, sentence split, line saving.
- `web_test/index.html` + `pcm-worker.js`: record from browser mic via **AudioWorklet**, downsample to 16 kHz, send raw PCM over WebSocket. **Same format iOS will send.** Shows live lines with an Explain button. Explanations come as Markdown (`**Meaning:**`): show `**text**` as bold, not as stars.
- The server serves the page at `http://127.0.0.1:8765/test/`. Mic settings: echo cancel **off** (so a recording played on the Mac speakers is not removed), noise suppression off, auto gain on.
- **Done when:** I talk into the Mac and see sentence-level lines appear in 1–3 seconds. Also tested with a real meeting recording played through my Mac speakers.

### Phase 3: iPhone app

- SwiftUI screens:
  - **Live:** Listen/Stop, lines list, Explain sheet, **star button on each line**, **"tag speaker" long-press menu on each line**, "Explain with more context" option in the Explain sheet. The Explain sheet shows the explanation as Markdown (`AttributedString(markdown:)`), so `**Meaning:**` shows as bold.
  - **History:** list of sessions.
  - **Session detail:** lines, summary, words, starred lines.
  - **Words:** saved words and phrases.
  - **Settings:** server URL, "Keep screen on during listening" toggle.
- AVAudioEngine capture → convert to 16 kHz mono PCM → WebSocket (same shape as the browser).
- **Background audio mode on** (`UIBackgroundModes = ["audio"]`).
- `AVAudioSession` set to `.playAndRecord`, `.measurement` mode (hears the whole room; `.voiceChat` pushed far voices down, see decision #21), `.allowBluetooth` + `.defaultToSpeaker`.
- Mic permission string in `Info.plist`.
- **WebSocket auto-reconnect** on drop (3 tries, 1 second apart).
- **Save session state per line** so a crash does not lose data.
- **Resume session prompt** on app restart if a session is still open.
- **"Recording" indicator** always visible.
- **Done when:** I use it from my phone on cellular through Tailscale, can lock the screen during a meeting without losing audio, and can resume after an app restart.

### Phase 4: MCP server, summaries and words

- `POST /sessions/{id}/stop` creates the **chunked** summary and the word list.
- MCP server with the five tools, tested with MCP Inspector. For real use, a local MCP app (LM Studio). No cloud AI apps (decision #15).
- **Done when:** I can ask "what did they say about Friday?" and get the right lines back, and I can get a good summary of a 45-minute meeting.

### Phase 5: polish

- launchd service, auto-restart, log rotation.
- Daily Postgres backup with `pg_dump` to a local folder (keep the last 14 days).
- Optional: who is speaking (auto speaker diarization), a daily "words to learn" list, export a session to text.

## Features saved for v2 (not v1)

- **Rolling summary** stored in `sessions.memory` — a short running summary updated every ~20 lines. Makes Explain much smarter for long sessions. We added the column already so v2 is a clean upgrade.
- **Speaking coach mode:** app listens to me (not others), gives grammar tips, filler-word counts, pronunciation hints. Uses Ollama for grammar + a separate tool (likely a pronunciation model) for sound-level feedback. Same local-only rules.
- **Capture online meetings and calls.** iOS gives the mic to a phone call, and no app can record the call (found in a test on 2026-11-04). Options: capture the Mac's own sound (meeting app on the Mac Mini), share a Chrome tab's sound (meeting on another laptop), or put the call on speaker and let a second device listen. After a call: iPhone call recording (iOS 18.1+) → upload to `/transcribe`.
- **Safe audio on a weak network.** Found in a test on 2026-11-04: in Airplane mode, the iPhone kept "sending" audio and got no error, so words were lost with no warning. Plan: a ping every 2 s; warn after 4 s with no answer; keep unconfirmed audio on the phone and send it after reconnect; after the 3 quick tries, keep trying every 5 s (keep up to 10 min of audio).
- **"Explain differently" button:** regenerates the explanation with a simpler prompt when the first one is unclear.
- **LLM transcript clean-up before summary:** one extra pass to fix small Whisper errors before summarizing.

## Coding rules

- Python: type hints, small functions, `ruff` for lint and format.
- Keep config in `.env`, never hard-code paths, ports or model names.
- Every endpoint and MCP tool has at least one pytest test.
- Load the Whisper model once at startup, not per request.
- Handle the obvious failures with clear messages: Ollama not running, model not pulled, bad audio format, WebSocket drop.
- **Simple English in all user-facing text and comments.** Short sentences. Common words.
- Git: small commits with clear messages, one feature per commit.

## Setup notes (Mac Mini M4 16 GB)

```bash
brew install ollama ffmpeg python@3.11 postgresql@17
brew services start ollama
brew services start postgresql@17
ollama pull gemma4:12b-it-qat

# Postgres: make the user and the two databases (real + tests)
export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"   # also add this line to ~/.zshrc
createuser listen
createdb -O listen listen
createdb -O listen listen_test

cd server && python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8765   # while coding
# normal use: the launchd service runs `python -m app.main` (see ops/README.md)
tailscale serve --bg 8765        # phone reaches it at https://<mac-name>.<tailnet>.ts.net
```

- System Settings → Energy: prevent automatic sleep; start up automatically after a power failure.
- FileVault on.
- Postgres must listen on `127.0.0.1` only. Check with: `psql -d listen -c "SHOW listen_addresses;"` → `localhost`.
- iPhone app: a free Apple ID lets me install from Xcode, but the app expires after 7 days. The $99/year developer account removes that limit.

## Decisions log (for future me)

All the design calls below were made during planning. Keep them in mind when extending the code.

| # | Topic | Decision | Why |
|---|---|---|---|
| 1 | Audio cutting | Cut on silence (VAD). 300 ms threshold. 10 s max chunk. 0.5 s look-back. Drop look-back words only after a forced cut. Forced cut goes in the quietest spot of the last 2 s. | Simplest code. Meetings have pauses. Upgrade to sliding overlap only if Phase 2 test shows word clipping. The look-back rule and quiet-spot cut came from tests: without them, first words were lost and Whisper made up words at the cut. |
| 2 | WebSocket partial frames | Removed. Only `line` and `error`. | Whisper is not real-time. Partials would run Whisper many times and show changing text. |
| 3 | Search | Postgres full-text search: a generated `tsvector` column + GIN index on `lines`. (Was: SQLite FTS5 + 3 triggers. Replaced by #11.) | Postgres keeps the search column up to date by itself. No triggers to forget. |
| 4 | Explanations | One per line, cached. `UNIQUE(line_id)`. | Same line = same meaning. Fast. Cheap. |
| 5 | Explain context | 3 lines before. Config knob. "Explain more" button uses 15. | Pronouns and topic usually sit in the last 3 lines. User controls when to go deeper. |
| 6 | Sentence lines | Walk through Whisper's timed words. Close a sentence on `. ? !` (not after short forms like `Mr.`). Times come from the first and last word. | Short tappable lines. One thought per line. Better UX in meetings. Walking the words (not splitting text, then matching times back) cannot get the times wrong. |
| 7 | Browser mic in Phase 2 | Raw PCM via AudioWorklet. | Same format as iPhone. One server input path. Phase 2 tests the real Phase 3 server code. |
| 8 | Summaries | Topic-wise. One step if the meeting fits in one ~1500-word chunk; else chunk + combine. Fixed format. "None." instead of made-up items. | 8B model has "lost in the middle" problem, so long meetings are chunked. First test (2026-11-05): fixed "3 to 6 bullets" and forced sections made the model invent decisions and to-dos, and two steps on a short meeting lost the result. |
| 9 | iOS background | Audio mode + `.playAndRecord` + auto-reconnect + resume. | iOS kills background apps. These are the minimum settings to keep listening when locked. |
| 10 | MCP transport | Streamable HTTP. | Works over Tailscale for phone + other devices. Can add stdio wrapper later if Claude Desktop needs it. |
| 11 | Database | Plain local PostgreSQL 17 from Homebrew. Not SQLite. Not Supabase (cloud or local). | I want to learn Postgres. Better search, and `pgvector` later. Local only, so privacy stays the same. Homebrew, not Docker: fewer moving parts and less RAM. Supabase cloud breaks the privacy rule. Local Supabase needs 2–4 GB RAM and we would not use its extra features. |
| 12 | Explanation format | Keep Ollama's Markdown (`**bold**` labels). Do not strip it. The iPhone app and the browser page show it as bold. | Bold labels (Meaning, Tricky words, Example) are easier to read in a meeting. SwiftUI shows Markdown with one line of code. |
| 13 | Live line quality | Hold short/cut-off lines and re-run Whisper on the joined audio. Give Whisper context + a word list. Drop made-up noise text. | First real test (2026-11-03) showed sentences cut into pieces, made-up text on noise ("Thanks for watching!"), and wrong names ("Pria" for Priya). |
| 14 | Explain speed | Stream the answer (`/explain/stream`). Load the model **after the first line** of a live session (not at the start: loading 7 GB into the graphics chip starved the speech models, and the first lines came 20 s late), then ping Ollama while listening so it stays loaded. At server start, run the speech and speaker models once on `app/warmup.wav` (real speech, not silence: the name-boost tables are built while words are decoded; cold, the first line took 12 s). After Stop, the normal `OLLAMA_KEEP_ALIVE` (5 min) applies. | Measured on the M4: the model writes ~21 word-pieces/s, so a full answer takes 4–6 s, plus ~4 s to load a cold model. With streaming + warm-up, the first words show in 0.1–0.7 s. |
| 15 | MCP client | Local apps only (MCP Inspector, LM Studio). Not Claude Desktop. | The tools return meeting text. A cloud AI app would send it off the Mac. Decided 2026-11-05. |
| 16 | Who is speaking | sherpa-onnx + titanet voice model, threshold 0.4. Live label per line, then a two-pass check of all lines after Stop. Audio kept only until that check. Typed names always win. (Was: v2, speechbrain or pyannote.) | Light (no PyTorch, 38 MB model), offline, free license. titanet told people apart much better than wespeaker on far, quiet sound. pyannote needs PyTorch and a HuggingFace account. Live blocks by speaker read like a real conversation. Decided 2026-11-05. |
| 17 | Live words while people talk | The Live screen shows the phone's own text (Apple SpeechAnalyzer, on the phone, iOS 26+): one style, never cleared or replaced. Each piece has exact times, so it gets the speaker (and star, name) of the Mac lines at the same time. A bubble starts on a new speaker or a 10 s pause. Explain on live text sends the text. History, summary, words and search use the Mac's Whisper lines. No iOS 26: the Live screen shows the Mac lines. | I wanted to see the words as they are said, like dictation, in one smooth text. A first try (gray preview replaced by Mac lines) felt like two things and missed short replies. The phone text is local and never saved. Decided 2026-11-08. |
| 18 | Speech-to-text engine | Parakeet TDT 0.6B v2 on MLX (graphics chip), beam search with the word list boosted at 3.0. Whisper `small.en` stays as a fallback behind `STT_ENGINE`. | Measured on this Mac (2026-11-09): 0.25 s per chunk vs 1.5 s for Whisper on the CPU; live delay 1.8 s avg / 3.0 s max vs 2.7 / 4.8. On a test with computer voices Whisper was a little more accurate (5.7% vs 7.7% wrong words); published tests on real meetings favor Parakeet, and real recordings decide. Boost 5+ breaks the text. Research report: `reports/Local speech and LLM model choices.md`. |
| 19 | Language model | Gemma 4 12B (QAT, 4-bit) via Ollama. Fallback `llama3.1:8b`. | Measured on this Mac on 3 saved sessions (2026-11-09): Gemma 4 12B gave the most faithful summaries (all topics, right decisions and to-dos, fewest invented details). Cost: 7.4 GB (llama 5.0), 13 tok/s, first Explain words after 1.0 s (llama 0.6 s). Qwen3.5 9B q4 fits in 4.7 GB but dropped the Decisions/To do blocks on one session every time. Qwen3.5 4B and Gemma 4 E4B missed idioms or broke the format; Qwen3 8B invented details; gpt-oss-20b needs 14 GB. Full table in `reports/`. Close Xcode (3 GB) during meetings. |
| 21 | Quiet sound | Make quiet sound louder before the speech detector (auto level, max 30x, slow). | First team meeting with the phone on the table: sound came in at 1/60 of the normal level. The speech detector skipped most of it: 10 lines saved, while the speaker model heard 103 s of talk and a whole speaker was missing. Replay with auto level: 39 lines, 36 of them inside real talk. The phone mic mode is the other half of the fix (`.voiceChat` suppresses far voices). |
| 22 | Names and work words | Keep the Parakeet boost for `WHISPER_WORDS`, and add `WORD_FIXES` (wrong=right) after transcription. Tune the boost on kept recordings with `tools/replay_stt.py`, not by guessing. | A podcast test (2026-12-08, 1.5 m, sessions 65–68) showed the boost writing short letter words from the list ("ISP", "PMM", "MCP", "GTM", "Jira") where nobody said them, and they went into the summary. Long, unusual names in the list came out right; a search of saved meetings found only two names spelled wrong (like "Pria" for "Priya"). The real word list and fix list stay in `.env`, never in git. |
| 23 | Language model in the cloud | Claude for explain, summary and words: Haiku 5.5 explains (streamed, thinking off), Opus 5.5 writes the summary and the words (one call on the whole meeting, JSON shape for words, server-side fallback on). `LLM_PROVIDER=ollama` keeps the old local path. Speech to text and speakers stay on the Mac; only text goes to Claude, never audio. No warm-up pings with Claude. Token counts (never text) go to the log. | Decided 2026-12-08. Gemma on the Mac used 7.4 GB and slowed the speech models (slow frames while listening), and Claude writes better summaries and explanations. Cost for one user is small: about 20–40 cents for a 1-hour meeting (Opus reads it twice), well under 1 cent per Explain. Later (step 4) the phone will call Claude for Explain when the Mac is off. This changes the old "no cloud AI" rule on purpose. |
| 20 | Speaker engine | Nemotron-3-Diarization (PyTorch + Transformers on MPS) by default; sherpa-onnx voice prints stay as `SPEAKER_ENGINE=embeddings`. | Tested 2026-11-09 in a separate folder first: 12/12 turns right clean and noisy, ~50 ms compute per step, under 1 GB with PyTorch. The voice-print engine split one person into many on real far-away audio. PyTorch is a heavy package (1 GB on disk), accepted for this gain. NeMo-Speech.cpp (NVIDIA's C++ runtime, no PyTorch, can also do streaming ASR + speakers + name boosting in one server) is a later experiment. |

## Non-negotiables (please re-read before every change)

1. No cloud AI, except Claude for text (decision #23). Never send audio to the cloud.
2. Don't bind servers to `0.0.0.0`.
3. Don't log transcript text in production.
4. Ask before adding a new dependency.
5. Finish each phase. Stop. Let me test.
6. Simple English, always.
