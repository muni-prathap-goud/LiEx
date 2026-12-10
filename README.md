# LiEx — Listen and Explain

*Say it "LEE-ex": **Li**sten + **Ex**plain.*

**A meeting helper I built for myself as a non-native English speaker.** My iPhone listens
to the room. My Mac Mini turns the speech into text and labels who is speaking. I can tap
any line to get a simple-English explanation. When the meeting ends I get a summary by
topic, the decisions, a to-do list, and new words to learn.

![Live lines and Explain in the app](docs/demo.gif)

[Watch the demo video with sound (2 min 19 s)](docs/demo.mp4): live lines with speakers,
Explain on one sentence, Explain everything one person said, Stop, and the summary.
Recorded in the iPhone Simulator with a 2-minute excerpt of a public meeting recording
([AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), ES2002a, CC BY 4.0), made
by [ops/make_demo.sh](ops/make_demo.sh). The wait while Claude writes the summary is cut
out. On a real iPhone the words also appear word by word while people talk; the Simulator
cannot show that.

## Why I built it

In team meetings people talk fast, use idioms, and say names and work words I do not
know. I did not want to miss anything, and I wanted to understand what was said in plain
English, in the moment and afterwards. I also did not want my meeting audio to go to
someone else's cloud. So the audio stays on my own devices.

## What it does

- **Live text while people talk.** The iPhone shows words at once (Apple's on-device speech
  engine). The Mac makes the saved lines with NVIDIA Parakeet, which is better with names.
- **Who is speaking.** One block per turn, with the speaker's name and color, from NVIDIA
  Nemotron-3-Diarization, live and again after Stop. Tap the name to give it a real name.
- **Explain.** Tap a sentence: the meaning in simple English, the tricky words, one example.
  The first words show in about 1 second.
- **Explain everything one person said.** Tap the name: what they said in short, their
  main point, and the tricky phrases they used.
- **After Stop:** a summary by topic with decisions and to-dos, plus words and phrases to
  learn. "Words for today" shows five of them every day.
- **Search old meetings**, share a session as text, and ask about meetings through MCP tools.

## Results I measured

I tested every big choice on this Mac, with real recordings, before I kept it.
The full log of decisions is in [CLAUDE.md](CLAUDE.md#decisions-log-for-future-me).

| Question | What I tried | Result |
|---|---|---|
| Which speech-to-text model? | Whisper small.en vs Parakeet TDT 0.6B | Parakeet: 0.25 s per chunk vs 1.5 s. Live delay 1.8 s on average vs 2.7 s. |
| Phone on the table, voices far away | Make quiet sound louder before the speech detector | A real quiet meeting: 10 lines saved before, 39 after (36 of them real talk). |
| iPhone mic mode | "Voice chat" mode vs "measurement" mode | Measurement mode heard more far voices: 58 lines vs 51 on the same test. |
| Names and work words | Boost strength for the name list, tested on kept recordings | Boost 3.0 made up list words 12 times; boost 2.0 only 2 times. |
| Who is speaking | Voice prints vs Nemotron-3-Diarization | Nemotron: 12 of 12 speaker turns right (3 voices, clean and with room noise). |
| Which language model? | Six local models on 3 saved meetings, then Claude | Gemma 4 12B wrote the most faithful summaries, but used 7.4 GB and slowed the speech models. Now Claude does the text jobs: the Mac's memory stays free for speech, Explain starts in about 1 s, and a 1-hour meeting costs about 20–40 cents (estimate). |

## How it is built

```
iPhone app (SwiftUI)  --audio over WebSocket-->  Mac Mini (Python, FastAPI)
  live words on the phone                          ├─ Parakeet (speech to text, MLX)
                                                   ├─ Nemotron-3-Diarization (who speaks, PyTorch)
                                                   ├─ Claude API: Haiku explains, Opus summarizes
                                                   │    (or Ollama on the Mac: LLM_PROVIDER=ollama)
                                                   ├─ PostgreSQL (sessions, lines, words, search)
                                                   └─ MCP server (search and ask about meetings)
```

- The phone reaches the Mac only over [Tailscale](https://tailscale.com), a private
  network between my own devices. The server never listens on a public address.
- About 260 automated tests (pytest) cover the audio cutting, sentences, speakers, API,
  database, and the language model calls (with a fake network, so tests cost nothing).

## Privacy

- **Audio never leaves my devices.** Speech-to-text and speaker labels run on the Mac.
- Only **text** goes to Claude: the line I want explained (with a few lines before it), or
  the lines of one meeting for the summary. One setting switches back to a fully local
  model.
- Meetings are stored in a local PostgreSQL database on the Mac, with the disk encrypted.
  Transcript text is never written to the logs.
- The app always shows a clear "Recording" state and never records unless I start it.
- API keys live only in a local `.env` file, never in git.

## How I worked

I designed the system, made the decisions, and tested every step in real meetings.
I wrote the code together with [Claude Code](https://claude.com/claude-code) as my coding
partner, in small steps: plan, build, test on the Mac, measure, then decide.
[CLAUDE.md](CLAUDE.md) is the design file Claude Code reads in every session: the rules,
the database, the API, the prompts, and every decision with the reason behind it.
[reports/](reports/) has the research behind the model choices.

## Run it yourself

You need a Mac with Apple Silicon and 16 GB of memory (I use a Mac Mini M4), an iPhone with
iOS 26, Xcode, Tailscale on both devices, and a
[Claude API key](https://platform.claude.com) (or [Ollama](https://ollama.com) to stay
fully local).

```bash
brew install ffmpeg python@3.11 postgresql@17
brew services start postgresql@17

export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"
createuser listen
createdb -O listen listen
createdb -O listen listen_test

cd server
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env`: your Claude API key (`ANTHROPIC_API_KEY`), the names people say in your
meetings (`WHISPER_WORDS`), and your Tailscale name. For the first start set
`WHISPER_OFFLINE=false` so the speech models download, then set it back to `true`.

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8765
tailscale serve --bg 8765
```

Open `ios/ListenExplain/ListenExplain.xcodeproj` in Xcode, run it on your iPhone, and put
your Mac's Tailscale address (`https://<your-mac>.<your-tailnet>.ts.net`) in the app's
Settings.

- Fully local instead of Claude: `brew install ollama`, `ollama pull gemma4:12b-it-qat`,
  and `LLM_PROVIDER=ollama` in `.env`.
- Run the server at login, with a daily database backup: [ops/README.md](ops/README.md).
- Tests: `cd server && pytest` (they use the `listen_test` database only).

## Licence

MIT. See [LICENSE](LICENSE).
