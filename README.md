# Listen and Explain

A personal meeting helper for a non-native English speaker. My iPhone listens to the
room, my Mac Mini turns the speech into text, and I can tap any line to get a simple
English explanation. When the meeting ends I get a summary, a to-do list and a list of
new words. Everything runs on my own Mac. No cloud AI, no data leaves my home network.

I built it for myself, with Claude Code as a helper. It is a hobby project, not a product.

## Demo

![Live lines and Explain in the app](docs/demo.gif)

[Watch the demo video (1 min 27 s)](docs/demo.mp4): lines with speakers, Explain, Stop, and the summary.
Recorded in the iPhone Simulator. The meeting audio is a 2-minute excerpt of a real meeting
from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (meeting ES2002a,
CC BY 4.0). One thing the Simulator cannot show: on a real iPhone the words also appear
word by word while people talk (the phone's own speech engine); here you only see the
Mac's lines, which follow 1 to 3 seconds later.

## What it does

- **Live text while people talk.** The iPhone shows the words right away (Apple's on-device
  speech engine). The Mac makes the saved lines with NVIDIA Parakeet, which is better with
  names and work words.
- **Who is speaking.** One bubble per person. Labels come from NVIDIA Nemotron-3-Diarization,
  live and again after Stop. Long-press a bubble to give the speaker a name.
- **Explain.** Tap a bubble, get the meaning in simple English, the tricky words, and one
  example. Made by Gemma 4 12B through Ollama, on the Mac.
- **After Stop:** a summary by topic with decisions and to-dos, plus words and phrases to
  learn. A "Words for today" list shows five of them every day.
- **Search old meetings** and ask questions about them through MCP tools (for local AI apps
  only).
- **Share** any session as a plain text file.

## How it is built

```
iPhone app (SwiftUI)  --audio over WebSocket-->  Mac Mini (Python, FastAPI)
                                                   ├─ Parakeet (speech to text, MLX)
                                                   ├─ Nemotron-3-Diarization (who speaks, PyTorch)
                                                   ├─ Ollama + Gemma 4 12B (explain, summarize)
                                                   └─ PostgreSQL (sessions, lines, words)
```

The phone reaches the Mac only over Tailscale (a private network between my own devices).
The Mac never listens on a public address.

## Privacy, in short

- Speech-to-text, speaker labels and the language model all run on the Mac (and the live
  preview text on the phone). No OpenAI, Anthropic, Google or any other hosted AI.
- Recordings and text stay in a local PostgreSQL database on the Mac, disk encrypted.
- The app always shows a clear "Recording" state. It never records unless I start it.

## What you need

- A Mac with Apple Silicon and 16 GB of memory (I use a Mac Mini M4), macOS 26 or newer.
- Python 3.11, [Ollama](https://ollama.com), PostgreSQL 17 (Homebrew), ffmpeg.
- An iPhone with iOS 26 or newer, Xcode to install the app, and
  [Tailscale](https://tailscale.com) on both devices.

## Setup

```bash
brew install ollama ffmpeg python@3.11 postgresql@17
brew services start ollama
brew services start postgresql@17
ollama pull gemma4:12b-it-qat

export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"
createuser listen
createdb -O listen listen
createdb -O listen listen_test

cd server
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit: names in WHISPER_WORDS, your Tailscale name
# First start with WHISPER_OFFLINE=false so the speech models download, then set it back to true.
uvicorn app.main:app --host 127.0.0.1 --port 8765

tailscale serve --bg 8765       # the phone reaches https://<your-mac>.<your-tailnet>.ts.net
```

Open `ios/ListenExplain/ListenExplain.xcodeproj` in Xcode, run it on your iPhone, and put
your Mac's Tailscale address in the app's Settings.

To run the server at login, with a daily database backup, see [ops/README.md](ops/README.md).
Tests: `cd server && pytest` (they use the `listen_test` database only).

## More

- [CLAUDE.md](CLAUDE.md) has the full design: the rules, the database, the API, the prompts,
  and a log of every decision and why.
- [reports/](reports/) has the research behind the model choices.

## Licence

MIT. See [LICENSE](LICENSE).
