# Local STT engines for live meeting transcription on a Mac Mini M4 (16 GB)

Scope: options that could replace or speed up faster-whisper `small.en` (CPU, int8) inside a Python 3.11 FastAPI server. Researched 2026-11-09. All numbers carry their source; hardware and measurement method differ between sources, so compare within one table before comparing across tables. Anything older than 2025 is marked.

Reference point (from the task brief, not a published source): today the server spends ~1.5 s of Whisper compute per ~4 s chunk of audio with `small.en` on CPU int8, i.e. roughly 2.7x real time.

---

## Key question 1: Whisper on Apple Silicon GPU/ANE (mlx-whisper, whisper.cpp Metal/CoreML, WhisperKit, lightning-whisper-mlx)

### Takeaway
On an M4, every GPU/ANE Whisper runtime is 5–7x faster than faster-whisper on CPU for the same model, and mlx-whisper is the easiest drop-in for a Python server (same `transcribe()` signature as openai-whisper, including `initial_prompt` and `word_timestamps`). On a single short utterance on an M4 24 GB, mlx-whisper large-v3-turbo took 1.02 s vs 6.96 s for faster-whisper large-v3-turbo CPU int8; parakeet-mlx took 0.50 s and FluidAudio CoreML Parakeet 0.19 s.

### Cited Findings

**Head-to-head on one M4 (single short utterance, "Which is the fastest transcription on my Mac?")**
- MacBook Pro M4 24 GB, average seconds per run, "large" tier: fluidaudio-coreml (parakeet-tdt-0.6b-v2-coreml) 0.19 s; parakeet-mlx (parakeet-tdt-0.6b-v2) 0.50 s; mlx-whisper (whisper-large-v3-turbo, no quantization) 1.02 s; insanely-fast-whisper (large-v3-turbo, MPS, batch 12) 1.13 s; whisper.cpp (large-v3-turbo-q5_0, CoreML on, 4 threads) 1.23 s; lightning-whisper-mlx (large, batch 12) 1.82 s; whisperkit (large-v3, Swift bridge) 2.22 s; whisper-mps (large) 5.37 s; faster-whisper (large-v3-turbo, CPU, int8, beam 1, 12 threads) 6.96 s — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest). Audio length, number of runs, memory, and date are not stated; the page footer says 2026. WhisperKit ran large-v3 (not turbo), so its row is not like-for-like.
- The same repo claims FluidAudio reaches about 110x real time on an M4 Pro (no table) — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest).

**mlx-whisper throughput on an M4 (long file, 8-bit models)**
- Apple M4, 32 GB, macOS 26.4.1, mlx-whisper 0.4.3, 8-bit `mlx-community` models, 38 min 54 s file, measuring only `mlx_whisper.transcribe()`: tiny 59.8 s (39.0x real time); base 54.6 s (42.7x); small 75.3 s (31.0x); medium 215.7 s (10.8x); large-v3 678.6 s (3.4x). No memory or WER measured — [Classmethod, 2026-05-06](https://dev.classmethod.jp/articles/20260506-macscribe-mlx-whisper/).
- Converted to seconds per minute of audio: small ≈ 1.9 s/min, medium ≈ 5.6 s/min, large-v3 ≈ 17.4 s/min (arithmetic from the figures above).
- A vllm-mlx benchmark on an M4 Max reports whisper-large-v3 at 24x and whisper-large-v3-turbo at 55x real time on a 46.7 s clip (M4 Max has far more GPU cores than the base M4) — [vllm-mlx audio benchmarks](https://vllm-mlx.is-a.dev/benchmarks/audio/).

**mlx-whisper API (Python)**
- `mlx_whisper.transcribe()` parameters include `initial_prompt` (docstring: for "proper nouns or custom vocabulary"), `word_timestamps`, `condition_on_previous_text`, `temperature` fallback tuple, `compression_ratio_threshold`, `logprob_threshold`, `no_speech_threshold`, `hallucination_silence_threshold`, `clip_timestamps`; default model `mlx-community/whisper-turbo`; no `hotwords` parameter — [ml-explore/mlx-examples transcribe.py](https://github.com/ml-explore/mlx-examples/blob/main/whisper/mlx_whisper/transcribe.py).
- PyPI: version 0.4.3 released 2025-08-29; Python >= 3.8; `word_timestamps=True` adds per-word timing under each segment's `"words"` key; 4-bit models can be made with `convert.py -q --q_bits 4` — [PyPI mlx-whisper](https://pypi.org/project/mlx-whisper/).

**whisper.cpp (Metal + CoreML)**
- RAM per model (whisper.cpp table): tiny ~273 MB, base ~388 MB, small ~852 MB, medium ~2.1 GB, large ~3.9 GB. Metal runs inference fully on the GPU; the CoreML encoder on the Neural Engine is "more than x3 faster" than CPU-only; ANEForge dispatches the encoder to the ANE and is ~2x faster than the CoreML encoder for tiny–medium; large-v3-turbo is a supported download; `q5_0` quantization is supported; no official Python bindings (community: pywhispercpp, whispercpp.py, aarnphm/whispercpp) — [ggml-org/whisper.cpp README](https://github.com/ggml-org/whisper.cpp).
- CLI flags: `--prompt` (initial prompt, capped at about half the text context), `--carry-initial-prompt` (prepend the prompt to every window), `-ml N` max segment length, `-sow` split on word, `-dtw MODEL` token-level timestamps, `-fa` flash attention (default on), `-bs` beam size (default 5), `-ac` audio context — [whisper.cpp cli README](https://github.com/ggml-org/whisper.cpp/blob/master/examples/cli/README.md).
- Word-level timestamps are "experimental" via `-ml 1` — [ggml-org/whisper.cpp README](https://github.com/ggml-org/whisper.cpp).
- The large-v3-turbo `q5_0` GGML file is 574 MB; the decoder has 4 layers instead of 32; a Pinggy test transcribed an 11 s clip in ~0.85 s on an M3 Pro with Metal — [Pinggy, Oct 2026](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).

**WhisperKit (Argmax)**
- Swift package (macOS 14+, Xcode 16+), `whisperkit-cli` via Homebrew, and a local server with an OpenAI-compatible API; no Python package for the SDK (the Python example is just the OpenAI client pointed at the local server). Supported models: large-v3 turbo (`large-v3-v20240930_turbo`), compressed turbo (`large-v3-v20240930_626MB`), base/base.en, small/small.en, tiny/tiny.en. Local server: `prompt` parameter, word and segment timestamps, SSE streaming; `--stream` mic streaming in the CLI; "custom vocabulary", real-time with speakers and WebSocket streaming are Pro SDK features; MIT license — [argmaxinc/WhisperKit](https://github.com/argmaxinc/WhisperKit).
- Measured on an M4 16 GB, macOS 15 (May 2026, WhisperKit argmax-oss-swift 0.18+): WhisperKit medium LibriSpeech WER 2.6%, RTF 0.22x, peak RSS 197 MB; cold start ~27 s on first run then cached; distil-large-v3 LibriSpeech WER 3.2%, RTF 0.12x; streaming mode kept the post-stop wait at 1.55 s (30 s audio) to 2.77 s (5 min audio) vs 4.36–34.44 s offline — [openquack Mac bench, May 2026](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).
- Argmax's WhisperKit paper reports 0.46 s latency for its streaming setup (not tied to M4) — [arXiv 2507.10860](https://arxiv.org/html/2507.10860v1).
- On an M5 Pro 48 GB (LibriSpeech test-clean, 200 utterances): WhisperKit Large-v3 Turbo FP16 WER 1.71%, RTF 0.084 (11.9x), peak RSS 0.4 GB; a native CoreML Whisper build WER 1.40%, RTF 0.089, 384 MB — [Soniqo benchmarks](https://soniqo.audio/benchmarks).

**lightning-whisper-mlx**
- 1.82 s on the M4 speedtest (large, batch 12), slower than plain mlx-whisper, and its output lost capitalization and the question mark — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest). On the openquack M4 bench, Lightning-Whisper-MLX 0.0.10 medium gave 16.7% WER on short multilingual clips — [openquack](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).

**Older context (2024)**
- On an M1 Max, mlx-whisper was measured 1.78x faster than whisper.cpp with the same model, and 30–40% faster on distil-large-v3 and large-v2-8bit — [Bill Mill, Aug 2024](https://notes.billmill.org/link_blog/2024/08/mlx-whisper.html); [Simon Willison, Aug 2024](https://simonwillison.net/2024/Aug/13/mlx-whisper).

### Inferences
- For the server's 4 s chunks, the single-utterance numbers (mac-whisper-speedtest) matter more than long-file RTF, because Whisper's encoder always processes a padded 30 s window, so per-chunk cost is roughly constant whatever the chunk length. On that basis mlx-whisper large-v3-turbo (~1.0 s per short utterance on an M4) is about the same compute as today's faster-whisper small.en CPU path (~1.5 s per 4 s chunk) but with a much better model; mlx-whisper small.en would be well under 0.5 s per chunk.
- mlx-whisper is the least-risk swap: same call shape (`initial_prompt`, `word_timestamps`, thresholds) as the current faster-whisper usage, pure Python, pip install, no Swift bridge.
- whisper.cpp's `--carry-initial-prompt` and WhisperKit's server `prompt` match the project's current "words inside the prompt" approach, so the custom vocabulary mechanism carries over unchanged for any Whisper runtime.
- Memory: Whisper small (~0.85 GB), medium (~2.1 GB), or large-v3-turbo (~0.6 GB disk at q5_0; ~1.6 GB fp16) all leave room for an 8B LLM (~5 GB at Q4) and a speaker-embedding model in 16 GB.

### Gaps
- No published WhisperKit benchmark for large-v3-turbo on a base M4; Argmax's benchmark space has M1/M2/M3 Max entries only — [argmaxinc/whisperkit-benchmarks](https://huggingface.co/spaces/argmaxinc/whisperkit-benchmarks/commit/2fefa85bcdf5548c0f70c5fe3db71d2f4f1a83ab).
- No source reports mlx-whisper peak RAM per model on an M4; the Classmethod test did not measure memory.
- The mac-whisper-speedtest page does not state the clip length, the number of runs, or the date.
- No measured WER for `small.en` specifically on meeting audio under any Apple Silicon runtime; the closest is WhisperKit `small` (multilingual) at 4.1% clean / 11.4% at 10 dB pink noise on an M4 — [openquack](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).

---

## Key question 2: Is Whisper large-v3-turbo on MLX/whisper.cpp fast enough on an M4 to replace small.en?

### Takeaway
Yes on speed: turbo on MLX or whisper.cpp Metal on an M4 takes about 1 s per short utterance, which is close to the current small.en CPU cost. But turbo's accuracy gain over small is smaller than it looks (leaderboard 7.64% vs large-v3 7.16%), and non-Whisper models (Parakeet) are both faster and more accurate on meeting audio, so turbo is a safe step, not the end point.

### Cited Findings
- M4 24 GB, single short utterance: mlx-whisper large-v3-turbo 1.02 s; whisper.cpp large-v3-turbo q5_0 with CoreML 1.23 s; faster-whisper large-v3-turbo CPU int8 6.96 s — [anvanvan/mac-whisper-speedtest](https://github.com/anvanvan/mac-whisper-speedtest).
- M3 Pro, whisper.cpp Metal, large-v3-turbo: 11 s clip in ~0.85 s — [Pinggy, Oct 2026](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).
- M4 Max, vllm-mlx: whisper-large-v3-turbo 55x real time, large-v3 24x — [vllm-mlx audio benchmarks](https://vllm-mlx.is-a.dev/benchmarks/audio/).
- M5 Pro, WhisperKit large-v3 turbo FP16: RTF 0.084 (11.9x), 0.4 GB peak RSS, LibriSpeech-clean WER 1.71% — [Soniqo benchmarks](https://soniqo.audio/benchmarks).
- Open ASR Leaderboard snapshot (Oct 9, 2026 update, with new private sets): Whisper large-v3 avg WER 7.16%, RTFx 470; large-v3-turbo 7.64%, RTFx 794 (H200 hardware) — [Pinggy, Oct 2026](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/). The leaderboard itself evaluates on 1x H200 — [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard).
- Turbo was not trained for translation; it is for transcription only — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).
- Distil-Whisper distil-large-v3.5 (756M): short-form OOD WER 7.08 vs turbo 7.30, long-form 11.39 vs 10.25, ~1.5x faster than turbo on long-form; GGML build exists for whisper.cpp; no MLX/whisper.cpp speed numbers found — [distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5); [distil-large-v3.5-ggml](https://huggingface.co/distil-whisper/distil-large-v3.5-ggml).
- Noise: WhisperKit medium went from 2.6% (clean) to 6.3% (5–20 dB SNR); small 4.1% to 11.4% at 10 dB pink noise; base 5.9% to 24.0%; tiny 7.2% to 27.3% — [openquack, M4 16 GB](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).
- The Whisper large-v3-turbo model needs ~6 GB VRAM in PyTorch, but only 574 MB on disk as q5_0 GGML — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).

### Inferences
- On a base M4, turbo via mlx-whisper should land near 1 s per chunk, so it replaces small.en at roughly today's latency with large-class accuracy. medium is a worse deal (mlx 10.8x real time, ~2.1 GB RAM, slower than turbo in every benchmark seen).
- The noise data suggests the step from small to a larger Whisper roughly halves WER on noisy audio, which is the owner's far-field case.
- If the goal is lower delay rather than equal delay, Parakeet (Q3) is the better target: 0.19–0.50 s per utterance on the same M4 test and better leaderboard WER than turbo.

### Gaps
- No like-for-like test of small.en vs large-v3-turbo on the same M4 under the same runtime with WER measured on meeting audio.
- No source measured large-v3-turbo hallucination rate on silence/noise under MLX; the project's existing noise-phrase filter will still be needed.

---

## Key question 3: Non-Whisper models (Parakeet, Canary, Kyutai, Moonshine, Voxtral, Qwen3-ASR, Granite, SenseVoice, Nemotron, SimulStreaming)

### Takeaway
Parakeet TDT 0.6B (v2 for English, v3 multilingual) is the clear candidate: top-tier WER (6.02% avg, AMI 11.16%), word timestamps, 0.07 s response on an M4 via CoreML, 66–130 MB RAM on the Neural Engine, a Python MLX port with beam search and word boosting, and CC-BY-4.0. Qwen3-ASR 1.7B is more accurate (5.40%) and has MLX ports at ~1–2.7 GB but no first-class timestamps or vocabulary mechanism. Nemotron 3.5 Transcribe has the best vocabulary feature but is 34B MoE and needs 19–35 GB on MLX, so it does not fit 16 GB.

### Cited Findings

**Open ASR Leaderboard snapshot (English, incl. private sets added Oct 9, 2026; RTFx on H200)** — [Pinggy, checked Oct 15, 2026](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/)
- Qwen3-ASR-1.7B: 5.40% WER, RTFx 819, Apache-2.0
- Cohere Transcribe (2B): 5.77%, RTFx 902, gated; no timestamps
- Canary-Qwen-2.5B: 5.94%, RTFx 862, CC-BY-4.0
- Granite Speech 4.1 2B: 5.96%, RTFx 545, Apache-2.0
- Parakeet TDT 0.6B v2: 6.02%, RTFx 5,988, CC-BY-4.0
- Parakeet TDT 0.6B v3: 6.18%, RTFx 6,132, CC-BY-4.0
- Granite Speech 5.0 470M TurboCTC: 6.38%, RTFx 21,174, Apache-2.0 (English only, non-autoregressive CTC, aimed at edge)
- Voxtral Small 24B: 6.38%, RTFx 101 (~55 GB bf16)
- Whisper large-v3: 7.16%, RTFx 470; large-v3-turbo: 7.64%, RTFx 794
- VibeVoice-ASR (8.7B): 8.16%, RTFx 216; accepts hotwords
- Voxtral Mini 4B Realtime: 8.44%, RTFx 103; streams over vLLM only, delay 240 ms–2.4 s
- Nemotron 3.5 ASR Streaming 0.6B: 9.75%, RTFx 1,343; cache-aware streaming, 80 ms–1.12 s chunks
- A separate Oct 29, 2026 article says NVIDIA Nemotron 3.5 Transcribe (released Oct 28) sits first among open models at 5.33% with RTFx 462 — [apidog, Oct 2026](https://apidog.com/tr/blog/best-open-source-speech-to-text-models/) (secondary source; not verified on the leaderboard itself).
- The OpenWhispr article (July 2026, earlier snapshot without private sets) lists Parakeet v3 6.34%, "Parakeet Unified (English-only)" 5.91%, Nemotron Speech Streaming EN 6.93%, Whisper large-v3 ~7.4% — [OpenWhispr, July 18, 2026](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).

**Parakeet TDT 0.6B v2 (model card)** — [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
- Greedy, no LM: avg 6.05%; AMI 11.16%; Earnings-22 11.15%; GigaSpeech 9.74%; LS clean 1.69%; LS other 3.19%; SPGI 2.17%; TEDLIUM 3.38%; VoxPopuli 5.95%.
- Noise (MUSAN): clean 6.05% → 10 dB 6.95% → 5 dB 8.23% → 0 dB 11.88% → −5 dB 20.26%. Telephony μ-law 8 kHz: 6.32%.
- Word, segment and character timestamps; word and segment on by default. Up to 24 min in one pass with full attention. Punctuation and capitalization. RTFx 3,380 at batch 128 on the leaderboard. CC-BY-4.0. Trained on ~120k h (Granary). Model card does not mention hotwords/context biasing.
- Parakeet v2 vs v3 on Apple CoreML (FluidAudio, M4 Pro): LibriSpeech test-clean WER v2 2.1% / v3 2.5%; RTFx v2 145.8x / v3 155.6x; FluidAudio recommends v2 for English-only — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks.md).
- Parakeet runtimes: NVIDIA NeMo, sherpa-onnx, parakeet-mlx (Apple Silicon), "parakeet-cli in whisper.cpp"; vLLM does not support it — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).
- INT8 ONNX Parakeet/Nemotron files are ~631–680 MB and run on CPU via sherpa-onnx — [OpenWhispr](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).
- parakeet-mlx (Python, Apache-2.0): `from_pretrained()` returns ParakeetTDT/RNNT/CTC/TDTCTC; default `mlx-community/parakeet-tdt-0.6b-v3`; `transcribe()` returns sentences with tokens carrying `start`/`end`/`duration`; `transcribe_stream(context_size=(left,right))` with `add_audio()`, `finalized_tokens` and `draft_tokens`; chunking with `chunk_duration` (120 s default) and `overlap_duration` (15 s); bf16 default, `--fp32` option; beam search (`Beam`, TDT/RNNT only, beam 5 default); `boost.words({...})` word boosting through `Beam(booster=...)`; booster state does not carry across chunks; no benchmark or memory numbers — [senstella/parakeet-mlx](https://github.com/senstella/parakeet-mlx).
- Parakeet via FluidAudio CoreML on the Neural Engine: ~66 MB working memory for the TDT encoder — [macparakeet blog](https://macparakeet-website.pages.dev/blog/whisper-to-parakeet-neural-engine); ~66 MB TDT alone, ~130 MB TDT+CTC — [FluidAudio custom vocabulary docs](https://docs.fluidinference.com/asr/custom-vocabulary).
- Parakeet v3 inside Superwhisper (Argmax ParakeetKit on the Neural Engine), Apple M4, Sept 3, 2026: macro WER 10.7%, response time 0.07 s; AMI Meetings WER 10.0% at 167x real time; Common Voice spontaneous 13.4% at 118x; Earnings 22 12.6% at 145x; LibriSpeech Other 5.9% at 144x — [Superwhisper Parakeet v3 benchmark](https://superwhisper.com/benchmarks/parakeet-v3).
- M5 Pro 48 GB, LibriSpeech-clean 200 utterances: Parakeet TDT v3 INT8 WER 2.37%, RTF 0.009 (117x), peak RSS 0.9 GB — [Soniqo benchmarks](https://soniqo.audio/benchmarks).
- A fine-tuned parakeet-mlx model card reports RTF 0.042 (~24x) on an M4 Mac Mini 32 GB — [NeurologyAI/neuro-parakeet-mlx (mirror)](https://hface.pages.dev/NeurologyAI/neuro-parakeet-mlx).

**Parakeet EOU (streaming variant, FluidAudio, M2)**
- LibriSpeech test-clean: 320 ms chunks WER 4.87%, RTFx 12.48x; 160 ms chunks 8.29%, 4.78x; 320 ms recommended — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks.md). Parakeet-EOU 120M on a Galaxy S23 CPU: RTF 0.21, 232 MB — [Soniqo](https://soniqo.audio/benchmarks).

**Canary**
- Canary-Qwen-2.5B 5.94% / RTFx 862 on the Oct 2026 snapshot — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/). NeMo's GPU-PB phrase boosting covers AED (Canary) models — [NeMo word boosting](https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/word_boosting.html). No Apple Silicon port or Mac benchmark found.

**Kyutai STT (delayed streams modeling)**
- `kyutai/stt-1b-en_fr`: ~1B, EN+FR, 0.5 s delay, semantic VAD; `kyutai/stt-2.6b-en`: ~2.6B, EN only, 2.5 s delay. Word-level timestamps. Python MIT, Rust Apache-2.0, weights CC-BY-4.0. MLX via `moshi-mlx` >= 0.2.6 (`python -m moshi_mlx.run_inference --hf-repo kyutai/stt-2.6b-en-mlx`), mic script `stt_from_mic_mlx.py`. The 1B model ran on an iPhone 16 Pro. Experimental text/audio prompt that can nudge spelling of a name ("Loonah" vs "Luna"), described as "very sensitive" — [kyutai-labs/delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling).
- Semantic VAD is "available in the Rust server, not yet in the other implementations" (PyTorch, MLX); Unmute's flush trick cuts end-of-speech wait to ~125 ms using ~4x faster-than-real-time processing — [kyutai.org/stt](https://kyutai.org/stt).
- stt-2.6b-en card: decoder-only Transformer (Moshi multistream), Mimi codec at 12.5 Hz, mean WER 6.4, RTFx 88.37, AMI WER 12.17; worked on audio up to 2 h; pretrained on ~2.5M h with whisper-timestamped pseudo-labels, finetuned on ~24k h — [kyutai/stt-2.6b-en](https://huggingface.co/kyutai/stt-2.6b-en).

**Moonshine (Useful Sensors / moonshine-ai)**
- Streaming Medium: 245M params (F32 safetensors), 14+14 layers, English only, MIT. WER: AMI 10.68, Earnings-22 11.90, GigaSpeech 9.46, LS clean 2.08, LS other 5.00, SPGI 2.58, TED 2.99, VoxPopuli 8.54, avg 6.65 (widget: 6.66, RTFx 448). Autoregressive decoder, so full-output latency grows with transcript length; 80 ms encoder lookahead; targets 0.1–1 TOPS and sub-1 GB memory. Runtimes named: HF Transformers and "Moonshine Voice" edge framework; no word timestamps, prompt, ONNX/CoreML/MLX mentioned on the card — [moonshine-ai/moonshine-streaming-medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium).
- Latency claims conflict: 59 ms on a MacBook Pro (end of speech to final text) vs 11,286 ms for Whisper large-v3 — [issoh.co.jp (JP)](https://www.issoh.co.jp/md/tech/11162); 107 ms on Mac, 269 ms Linux x86, 802 ms Raspberry Pi 5 — [smhn.info (JP)](https://smhn.info/202603-moonshine-voice-on-device-asr). Both are secondary.
- GGUF conversions exist for transcribe.cpp (tiny/small/medium) — [memoravox/moonshine-streaming-medium-gguf](https://huggingface.co/memoravox/moonshine-streaming-medium-gguf). Hyprnote's OWhisper supports Moonshine alongside whisper.cpp models — [HN thread via search](https://hn.nuxt.dev/item/44942731).

**Voxtral (Mistral, Apache-2.0)**
- Voxtral Mini 3B 2507 MLX conversions: 8-bit build ~5 GB, 6.60x real time on an M1 Max, author recommends 16 GB — [MarkusKaemmerer 8-bit](https://huggingface.co/MarkusKaemmerer/Voxtral-Mini-3B-2507-8bit-dense-encoder); 4-bit mixed build 3.2 GB — [Aayush9029 4-bit](https://huggingface.co/Aayush9029/voxtral-mini-3b-4bit-mixed); M5 Pro FLEURS-en RTF 0.07 (INT5) to 0.13 (FP16), WER ~4.6–4.7% — [aufklarer MLX builds](https://huggingface.co/aufklarer/Voxtral-Mini-3B-2507-MLX-8bit). Official card lists ~9.5 GB GPU memory in bf16 — [WhisperNotes (vendor blog)](https://whispernotes.app/blog/introducing-mistral-voxtral-models).
- Voxtral Mini 4B Realtime: 8.44% WER, streaming only via vLLM `/v1/realtime` — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).

**Qwen3-ASR**
- 1.7B: 5.40% WER leaderboard; streaming only through vLLM; timestamps need the separate Qwen3-ForcedAligner-0.6B — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).
- MLX on M5 Pro (LibriSpeech-clean): 1.7B 5-bit WER 1.32%, RTF 0.027 (36x), 1.92 GB RSS; 1.7B 8-bit 1.52%, 0.033, 2.7 GB; 0.6B 8-bit 1.82%, 0.015 (66x), 1.3 GB; 0.6B 4-bit 2.20%, 0.012 (86x), 1.0 GB; 0.6B CoreML INT8 3.02%, RTF 0.098, 1.4 GB — [Soniqo benchmarks](https://soniqo.audio/benchmarks).
- Python MLX packages: `qwen3-asr-mlx` (M1+) — [PyPI](https://pypi.org/project/qwen3-asr-mlx/); `mlx-qwen3-asr` (0.6B default, 1.7B for accuracy) — [PyPI](https://pypi.org/project/mlx-qwen3-asr/).

**Granite Speech (IBM, Apache-2.0)**
- 4.1 2B: 5.96%; `-plus` variant adds speaker labels and word timestamps; 5.0 470M TurboCTC: 6.38%, RTFx 21,174, English only, CTC — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/). MLX port of Granite Speech 4.0 1B with selective-int8 exists; file-based only — [appautomaton/mlx-speech](https://github.com/appautomaton/mlx-speech).

**Nemotron (NVIDIA)**
- Nemotron Speech Streaming 0.6B (cache-aware conformer transducer): int4 k-quant ONNX 0.67 GB (FP32 2.47 GB, int8 1.28 GB). WER by algorithmic delay (PyTorch): 5.6 s → 7.10%; 1.12 s → 7.46%; 0.56 s (left ctx 10) → 7.28%; 0.56 s (left ctx 2) → 8.51%; 0.16 s → 8.04%; 0.08 s → 8.91%; batch 7.07%. Int4 ONNX on CPU: 8.20% at 0.56 s, 8.89% at 0.16 s. Time-to-first-token "well under 0.7 s" at the 0.56 s config. Tested on AMD EPYC and H100 only; custom vocabulary not evaluated — [Microsoft CoreAI, arXiv 2604.14493, Apr 2026](https://arxiv.org/html/2604.14493v1).
- Nemotron Streaming INT8 on M5 Pro: WER 2.82% (LS-clean), RTF 0.058 (17x), 961 MB — [Soniqo](https://soniqo.audio/benchmarks). Python MLX port `nemotron-asr-mlx` (0.1.0 lists a mic stream command; 0.2.0 says batch mode) — [PyPI nemotron-asr-mlx](https://pypi.org/project/nemotron-asr-mlx/).
- Nemotron 3.5 Transcribe (Oct 28, 2026, OpenMDW-1.1): 34B total / ~4.3B active; "Context terms:" in the text instruction; CTC head for word timestamps and speaker tags; NVIDIA-reported WER: Open ASR mean 4.71 vs Whisper large-v3 6.66; AMI 7.81 vs 13.63; Earnings-22 5.29 vs 7.99; named entities without term list 12.21 vs 29.56, with term list 2.20. MLX port (via mlx-audio) 35.1 GB at 8-bit, 19.3 GB at 4-bit; FluidInference Lite CoreML (encoder + CTC head only) 0.7–1.4 GB, ~500x real time on an M5 Pro, "rougher" transcript — [Nicolas Deville notes](https://notes.nicolasdeville.com/ai/nemotron-transcribe/).

**SimulStreaming / Whisper-Streaming**
- SimulStreaming merges Simul-Whisper's AlignAtt policy with the Whisper-Streaming interface; supports large-v3, beam decoding; recommends a GPU with >= 10 GB VRAM and says CPU "would be too slow for real-time"; no CIF truncation model for large-v3; latency figures are "computationally unaware" (compute time excluded) — [ufal/SimulStreaming](https://github.com/ufal/SimulStreaming).

**SenseVoice**
- Listed only as a model sherpa-onnx supports; not benchmarked in the sources found — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).

**Other Apple-Silicon speech toolkits**
- soniqo/speech-swift: Swift toolkit running Nemotron streaming on CoreML and MLX, Parakeet, Qwen3-ASR, Omnilingual CTC — [soniqo/speech-swift](https://github.com/soniqo/speech-swift). Omnilingual CTC 300M MLX 4-bit: RTF 0.005 (222x), 0.4 GB, WER 4.26% on LS-clean — [Soniqo](https://soniqo.audio/benchmarks).
- A C++ port of Parakeet that drops PyTorch exists (parakeet.cpp) — [LocalAI blog](https://localai.io/blog/parakeet-cpp-asr-on-cpu/).

### Inferences
- Parakeet TDT 0.6B v2 is the best fit for all five owner criteria at once: lower delay (0.07–0.5 s per utterance on M4), better WER than Whisper turbo on AMI-style meeting audio (11.16% vs Whisper large-v3 13.63% on AMI per NVIDIA), word timestamps built in, ~0.1–1 GB RAM, and a Python path (parakeet-mlx) with word boosting.
- Qwen3-ASR 0.6B/1.7B on MLX is the accuracy upgrade if timestamps can be dropped or replaced by a forced aligner; it costs 1–2.7 GB and has no documented vocabulary mechanism.
- Nemotron 3.5 Transcribe is out of reach on 16 GB (19–35 GB MLX); the CoreML "Lite" port is Swift-only and loses the term list feature.
- Voxtral Mini (3–5 GB) and Voxtral Realtime (vLLM only) do not fit the memory budget alongside an 8B LLM.
- Kyutai 1B is the only true token-streaming model with a Python MLX runtime, but its semantic VAD is Rust-server-only and its WER (2.6B: 6.4 mean, AMI 12.17) is no better than Parakeet.
- Moonshine medium is CPU-friendly and streams, but no word timestamps or vocabulary mechanism are documented, and its AMI WER (10.68) is close to Parakeet's.

### Gaps
- No Mac benchmark found for Canary-Qwen, Granite Speech, SenseVoice, or Voxtral Realtime.
- parakeet-mlx has no published RTF or RAM numbers from its author; the only M4 number (0.50 s per utterance) comes from the mac-whisper-speedtest page.
- Moonshine's two latency claims (59 ms vs 107 ms on Mac) disagree and both are secondary; the official docs were not fetched.
- Kyutai per-dataset WERs beyond AMI/mean are shown as a chart image, not numbers.
- The Nemotron 3.5 Transcribe leaderboard placement (5.33%) is from a secondary article and not confirmed on the leaderboard itself.
- The Hugging Face leaderboard Space itself was not fetched; the GitHub README only gives methodology (H200 hardware, dataset list) — [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard).

---

## Key question 4: Custom vocabulary / contextual biasing / hotword support (mechanisms)

### Takeaway
Whisper runtimes all take an initial prompt (text). Parakeet has three real biasing routes: parakeet-mlx beam-search word boosting (Python), FluidAudio's CTC word spotter (Swift, batch only, measured 85–99% recall), and NeMo/sherpa-onnx boosting (GPU-PB, CTC-WS, token-level hotwords with modified_beam_search). Nemotron 3.5 Transcribe has the strongest measured effect (named-entity WER 12.21 → 2.20) but cannot run in 16 GB. Qwen3-ASR, Moonshine, Voxtral and Granite have no documented mechanism.

### Cited Findings
- **Whisper / mlx-whisper:** `initial_prompt` docstring says it is for "proper nouns or custom vocabulary"; `condition_on_previous_text=True` feeds previous output as the next prompt; no `hotwords` parameter — [mlx_whisper/transcribe.py](https://github.com/ml-explore/mlx-examples/blob/main/whisper/mlx_whisper/transcribe.py).
- **whisper.cpp:** `--prompt` capped at about half the text context; `--carry-initial-prompt` prepends it to every window — [whisper.cpp cli README](https://github.com/ggml-org/whisper.cpp/blob/master/examples/cli/README.md).
- **WhisperKit:** local server `prompt` parameter; "custom vocabulary" is a Pro SDK feature — [argmaxinc/WhisperKit](https://github.com/argmaxinc/WhisperKit).
- **parakeet-mlx:** `boost.words({"trunks": 4.0})`, plus first-letter-uppercase boosting; must be wrapped with `boost.lift(..., model.vocabulary)` and passed as `Beam(booster=...)`; beam only for TDT/RNNT; booster state does not carry across chunks — [senstella/parakeet-mlx](https://github.com/senstella/parakeet-mlx).
- **FluidAudio (Swift/CoreML):** CTC-based keyword spotting from NeMo's CTC Word Spotter; runs TDT 0.6B for transcription plus Parakeet CTC 110M for spotting at ~40 ms frames; terms as `CustomVocabularyTerm` with canonical text plus aliases (phonetic variants map to the canonical spelling); defaults: spotter score −15.0, vocab CTC score −12.0, context-biasing weight 3.0, string similarity 0.52; batch only ("not supported with streaming ASR (Parakeet EOU)" because 160–320 ms chunks are too short); 1–50 terms "Excellent", 50–100 "Good", 100–230 tested; Earnings22 (771 files): WER 15.0%, vocab precision 99.3%, recall 85.2%, F 91.7%; RTFx 63.4x vs 156x TDT-only; peak RAM ~66 MB TDT alone, ~130 MB TDT+CTC — [FluidAudio custom vocabulary](https://docs.fluidinference.com/asr/custom-vocabulary).
- **Superwhisper measured (Parakeet v3 via Argmax ParakeetKit, M4):** Earnings 22 with vocabulary: recall 54.8%, F 70.3% (M4) / recall 91.5%, F 92.5% (M4 Max); phonetic vocabulary: recall 71.4% (M4) / 65.7% (M4 Max) — [Superwhisper Parakeet v3](https://superwhisper.com/benchmarks/parakeet-v3). (The large M4 vs M4 Max recall gap is unexplained on the page.)
- **NeMo:** GPU-PB phrase boosting for CTC, RNN-T/TDT and AED (Canary); CTC-WS word boosting needs a hybrid Transducer-CTC checkpoint and a context file with `word_spelling1_spelling2`; parameters `context_score` and `ctc_ali_token_weight`; models that capitalize by default (Canary, parakeet-tdt-0.6b-v2) need the key phrases capitalized in advance — [NeMo word boosting](https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/word_boosting.html); paper: Andrusenko et al., "Fast Context-Biasing for CTC and Transducer ASR models with CTC-based Word Spotter", June 2024 — [aitopics listing](https://aitopics.org/doc/arxivorg:6BF46F58).
- **sherpa-onnx:** hotwords only for transducer models and only with `modified_beam_search`; scored at token level; phrases must be converted with `sherpa-onnx-cli text2token` using `tokens.txt` (and BPE model) — [sherpa-onnx hotwords](https://csukuangfj.github.io/sherpa/onnx/hotwords/index.html). No doc or example naming Parakeet TDT specifically was found.
- **Nemotron 3.5 Transcribe:** "Context terms: Kaltura, REACH, Theresienwiese." in the instruction; named-entity WER 12.21 without list → 2.20 with list (NVIDIA-reported) — [Nicolas Deville notes](https://notes.nicolasdeville.com/ai/nemotron-transcribe/).
- **Kyutai:** experimental text/audio prompt; nudges spelling ("Loonah" vs "Luna"); "very sensitive to the prompt" — [kyutai-labs/delayed-streams-modeling](https://github.com/kyutai-labs/delayed-streams-modeling).
- **VibeVoice-ASR:** accepts hotwords, but 8.7B params and 8.16% WER — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/).
- **Not documented:** Qwen3-ASR, Cohere Transcribe (custom vocabulary and timestamps not mentioned) — [Pinggy](https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/); Moonshine card mentions no prompt or vocabulary — [moonshine-streaming-medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium); OpenWhispr's comparison does not mention custom vocabulary for any engine — [OpenWhispr](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).

### Inferences
- For a Python server, parakeet-mlx's `Beam(booster=boost.words({...}))` is the only Parakeet biasing path that needs no Swift and no NeMo/CUDA; its "state does not carry across chunks" note is fine for the project's 4–10 s chunk design.
- FluidAudio's CTC word spotter has the best measured numbers on Apple Silicon (precision 99.3%) but would need a Swift helper process or a port; it also only works in batch mode, which the project's chunk design already is.
- The Superwhisper data warns that Parakeet vocabulary recall can be mediocre (54.8%) on real earnings-call names with a straightforward boost; an alias list (phonetic variants → canonical) like FluidAudio's is the mechanism that fixes misspellings such as "Pria" → "Priya".
- Whisper prompt biasing is weaker (no score control, prompt-length cap) but is already proven in this project; it stays available with mlx-whisper unchanged.

### Gaps
- No source measures Whisper `initial_prompt` recall vs Parakeet boosting on the same name list.
- Whether sherpa-onnx hotwords work with the Parakeet TDT ONNX export is unverified.
- No source gives the parakeet-mlx boost weight scale or recall numbers.
- Qwen3-ASR's prompt/context behaviour for names was not found in any fetched source.

---

## Key question 5: Accent robustness (Indian-accented English)

### Takeaway
The only hard numbers are from the Svarah benchmark (2023): Whisper large 7.2%, medium 8.3%, base 13.6% vs 2.7/3.1/4.2% on LibriSpeech; an NVIDIA Conformer-large scored 14.6%. No Svarah or other Indian-English WER was found for Parakeet, Qwen3-ASR, Kyutai, Moonshine or Nemotron.

### Cited Findings
- Svarah: 9.6 h, 117 speakers (54 men, 63 women), 65 districts, 19 of 22 scheduled native languages; 1.4 h read, 6.4 h extempore, 1.7 h everyday use cases. WER (Svarah / LibriSpeech): Whisper base 13.6 / 4.2; Whisper medium 8.3 / 3.1; Whisper large 7.2 / 2.7; Wav2Vec2 large 24.9 / 1.8; HuBERT large 25.6 / 2.0; WavLM large 33.7 / 3.4; Data2Vec large 24.5 / 1.8; Conformer large (NVIDIA, 120M) 14.6 / 2.1; Azure en-US 20.9; Azure en-IN 21.3; Google en-US 30.0; Google en-IN 20.7 — [Svarah, Javed et al. 2023 (older than 2025)](https://ar5iv.labs.arxiv.org/html/2305.15760); dataset repo — [AI4Bharat/Svarah](https://github.com/AI4Bharat/Svarah).
- Whisper large "performs poorly on the utterances from everyday use cases with a WER of 11.2" (Svarah everyday subset) — [arXiv 2305.15760 PDF](https://arxiv.org/pdf/2305.15760).
- The Open ASR Leaderboard has a Hindi track (Voice Arena) but no Indian-English track — [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard).
- A multi-accent TTS "Voices" bucket on an M4: WhisperKit medium WER 1.3%, distil-large-v3 5.3% (synthetic accents, not Indian-specific) — [openquack](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).
- An HN commenter said MacWhisper's speaker detection is weak for non-native English speakers (anecdote) — [Hyprnote launch thread](https://hn.svelte.dev/item/44725306).

### Inferences
- Svarah shows a 2.5–3x WER penalty for Indian accents even on Whisper large, and a 7x penalty for the older NVIDIA Conformer; Parakeet is a newer, far larger-data NVIDIA model so the Conformer number should not be read as a Parakeet number.
- The project should keep its own small Indian-English test clip set; published data will not settle Parakeet vs Whisper on this axis.

### Gaps
- No Svarah or similar Indian-English WER found for Parakeet TDT, Nemotron, Qwen3-ASR, Kyutai, Moonshine, Granite, or Whisper large-v3-turbo.

---

## Key question 6: Latency architecture (true streaming vs chunk-based) and what meeting/dictation apps chose

### Takeaway
True token-streaming models with Apple Silicon runtimes are Kyutai (0.5 s delay), Nemotron Speech Streaming 0.6B (80 ms–1.12 s chunks, ~0.6 s effective at the recommended setting), Moonshine streaming, and Parakeet EOU (320 ms chunks). Whisper and Parakeet TDT are batch models; their "live" latency is chunk length plus compute, which on an M4 is ~1 s (Whisper turbo on MLX) or ~0.07–0.5 s (Parakeet). Shipping Mac meeting apps have moved from whisper.cpp to Parakeet (Meetily default, VoiceInk, Superwhisper, OpenWhispr), with Hyprnote still on a custom Whisper variant.

### Cited Findings

**Streaming vs batch**
- Whisper has no native streaming; live use re-runs the batch model over overlapping windows; Parakeet TDT is batch only; Nemotron streams with a configurable 80 ms–1.12 s latency budget; Whisper hallucinates text during silence, which transducer models resist — [OpenWhispr, July 2026](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).
- Nemotron streaming: effective latency ≈ algorithmic delay × (1 + 1/RTFx); TTFT "well under 0.7 s" at the 0.56 s config; int4 ONNX on CPU 8.20% WER at 0.56 s — [arXiv 2604.14493](https://arxiv.org/html/2604.14493v1). Applying the formula to the paper's RTFx (7.20 at 0.56 s; 2.87 at 0.16 s) gives roughly 640 ms and 216 ms (my arithmetic, not the paper's).
- Kyutai stt-1b-en_fr: 0.5 s delay; semantic VAD predicts when the speaker is done, delay adapts to content and intonation (Rust server only); flush trick ~125 ms end-of-speech wait — [kyutai.org/stt](https://kyutai.org/stt).
- Parakeet EOU streaming (M2): 320 ms chunks 4.87% WER / 12.48x; 160 ms 8.29% / 4.78x — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks.md).
- parakeet-mlx `transcribe_stream(context_size=(left,right))` exposes `finalized_tokens` and `draft_tokens` — [senstella/parakeet-mlx](https://github.com/senstella/parakeet-mlx).
- WhisperKit streaming on M4: post-stop wait 1.55 s (30 s) to 2.77 s (5 min) vs 4.36–34.44 s offline; WER within ±0.5 points — [openquack](https://larryxiao.github.io/openquack/blog/2026-05-whisper-mac-bench.html).
- Moonshine streaming: autoregressive decoder, full-output latency grows with transcript length; 80 ms lookahead — [moonshine-streaming-medium](https://huggingface.co/moonshine-ai/moonshine-streaming-medium).
- SimulStreaming (Whisper AlignAtt) needs >= 10 GB VRAM GPU; CPU "too slow for real-time" — [ufal/SimulStreaming](https://github.com/ufal/SimulStreaming).
- Superwhisper's shipped Parakeet v3 path on an M4: 0.07 s response time per clip — [Superwhisper Parakeet v3](https://superwhisper.com/benchmarks/parakeet-v3).

**What apps chose**
- **Meetily** (MIT): runs Whisper or Parakeet locally; "uses Parakeet-tdt-0.6b-v3 by default, converted to ONNX"; two swappable engines, whisper.cpp for compatibility and Parakeet (ONNX Runtime) for throughput; Ollama for summaries — [dev.to review 2026](https://dev.to/andrew-ooo/meetily-review-2026-privacy-first-ai-meeting-assistant-29h3); [bitdoze guide](https://www.bitdoze.com/meetily-self-hosted-ai-meeting-assistant/).
- **Hyprnote** (YC S25): default stack is Whisper (Rust `whisper-local` crate) plus HyprLLM (Qwen3 1.7B fine-tune); chose Whisper over Parakeet because it is "more lightweight and smaller", Parakeet "coming in the near future"; live transcription uses a "custom Whisper variant"; delay is "mainly an AI model problem"; speaker ID was not working at launch and the plan is segmentation + embedding models plus manual assignment — [HN launch thread](https://hn.svelte.dev/item/44725306). Hyprnote's OWhisper also supports Moonshine with whisper.cpp models — [HN Whispering thread](https://hn.nuxt.dev/item/44942731). Listings say Hyprnote offers Tiny, Base, or V3 Large Turbo — [brightcoding, Feb 2026](https://blog.brightcoding.dev/2026/02/17/hyprnote-the-private-ai-notepad-revolutionizing-meetings).
- **VoiceInk:** Whisper via whisper.cpp and Parakeet via FluidAudio on-device — [macparakeet blog](https://macparakeet-website.pages.dev/blog/whisper-to-parakeet-neural-engine); FluidAudio moves Parakeet from GPU (MLX) to the Neural Engine with ~66 MB working memory — same source.
- **Superwhisper:** Parakeet v3 available as a model choice, run on the Neural Engine via Argmax ParakeetKit — [Superwhisper benchmarks](https://superwhisper.com/benchmarks/parakeet-v3).
- **MacWhisper:** Whisper, model selectable; adopted WhisperKit/CoreML pipelines; no source confirms Parakeet support — [vext comparison](https://vext-web.pages.dev/blog/whisper-vs-parakeet); [macparakeet blog](https://macparakeet-website.pages.dev/blog/whisper-to-parakeet-neural-engine).
- **OpenWhispr:** ships six Whisper sizes (whisper.cpp), two Parakeet models and two Nemotron models (sherpa-onnx); rationale: Parakeet for accuracy/efficiency, Nemotron for streaming, Whisper for languages — [OpenWhispr](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).
- **Whispering** added Parakeet alongside Whisper; one user said recordings transcribe "at least 10x faster than Whisper" with better accuracy — [HN Whispering thread](https://hn.nuxt.dev/item/44942731).
- **Spokenly** offers local Parakeet and Whisper — [Spokenly](https://spokenly.app/blog/parakeet-vs-whisper).
- Energy: an independent benchmark cited by OpenWhispr reports NVIDIA transducers use ~8–10x less energy per hour of audio than Whisper — [OpenWhispr](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron).

**Speaker diarization alongside STT (memory budget context)**
- FluidAudio offline diarization (VBx) on the Neural Engine: DER 15.1% at 122x RTFx (VoxConverse); streaming diarization on AMI SDM: DER 26.2% at 223x (5 s chunks); Sortformer streaming on an M2: DER 31.7% at ~127x; pyannote community-1 runs at 1.5–2x on CPU and 20–25x on MPS — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks.md).

### Inferences
- Within the project's existing VAD-chunk design, switching the engine from faster-whisper CPU to parakeet-mlx (or mlx-whisper turbo) removes most of the compute wait: for a 4 s chunk, ~1.5 s today → ~0.5 s (parakeet-mlx) or ~1.0 s (mlx-whisper turbo) on an M4, per the one M4 head-to-head. The end-of-speech → text delay then becomes mostly the 300 ms VAD silence plus compute.
- True streaming (Kyutai, Nemotron streaming) would show words earlier, but costs: Kyutai's VAD is Rust-only, Nemotron streaming WER is 1–2 points worse than Parakeet batch, and neither has a documented Python vocabulary mechanism on Mac. For a "show final lines in 1–3 s" product, batch Parakeet on short chunks already meets the target.
- The app ecosystem trend (Meetily, VoiceInk, Superwhisper, OpenWhispr, Whispering) is Parakeet on CoreML/ONNX for English, with Whisper kept for languages; that matches the owner's English-only need.

### Gaps
- No end-to-end "end of speech → text on screen" measurement for a Python parakeet-mlx or mlx-whisper pipeline on an M4; the app numbers are Swift/CoreML (Superwhisper 0.07 s) or Swift WhisperKit.
- Hyprnote's current (late 2026) engine list, and whether it shipped Parakeet, is unconfirmed.
- No source measured Kyutai or Moonshine on an M4 with memory figures.

---

## Summary table (for the report writer; each cell's source is in the sections above)

| Engine / model | Avg WER (Open ASR, Oct 2026) | AMI WER | M4-class speed | RAM | Word timestamps | Custom vocab | Python on Mac | License |
|---|---|---|---|---|---|---|---|---|
| faster-whisper small.en CPU int8 (today) | n/a | n/a | ~1.5 s per 4 s chunk (task brief) | ~0.85 GB (whisper.cpp small figure) | yes | initial_prompt / hotwords | yes | MIT |
| mlx-whisper large-v3-turbo | 7.64% | n/a | 1.02 s per short utterance (M4 24 GB) | not measured (574 MB disk q5_0; ~1.6 GB fp16) | yes | initial_prompt | yes (pip) | MIT |
| whisper.cpp large-v3-turbo q5_0 + CoreML | 7.64% | n/a | 1.23 s per utterance (M4); 11 s clip in 0.85 s (M3 Pro) | ~0.6 GB disk | experimental (`-ml 1`, `-dtw`) | `--prompt`, `--carry-initial-prompt` | community bindings | MIT |
| WhisperKit large-v3 turbo | 7.64% | n/a | RTF 0.084 (M5 Pro); 2.2 s per utterance (M4, large-v3) | 0.4 GB RSS | yes | server `prompt`; vocab = Pro | no (CLI/server only) | MIT |
| Parakeet TDT 0.6B v2 (parakeet-mlx) | 6.02% | 11.16% | 0.50 s per utterance (M4) | not published (CoreML path 66 MB) | yes (word/segment/char) | beam + `boost.words` | yes (pip) | CC-BY-4.0 |
| Parakeet TDT 0.6B v3 (CoreML, Superwhisper/FluidAudio) | 6.18% | 10.0% (Superwhisper M4) | 0.07 s response, 117–167x (M4) | 0.9 GB RSS (M5 Pro INT8) / 66–130 MB (FluidAudio) | yes | CTC word spotter (Swift, batch) | no (Swift) | CC-BY-4.0 |
| Qwen3-ASR 0.6B / 1.7B (MLX) | 1.7B: 5.40% | n/a | RTF 0.012–0.033 (M5 Pro) | 1.0–2.7 GB | needs separate aligner | not documented | yes (pip) | Apache-2.0 |
| Nemotron Speech Streaming 0.6B | 9.75% (v3.5 streaming) | n/a | RTF 0.058 (M5 Pro INT8) | 961 MB | n/a | not evaluated | nemotron-asr-mlx / sherpa-onnx | OpenMDW |
| Kyutai stt-1b-en_fr | n/a (2.6B: 6.4 mean) | 2.6B: 12.17% | 0.5 s delay; no M4 number | not published | yes | experimental prompt | yes (moshi-mlx) | CC-BY-4.0 |
| Moonshine streaming medium | 6.65% (card) | 10.68% | 59–107 ms claimed (Mac, secondary) | <1 GB target | not documented | not documented | HF Transformers | MIT |
| Granite Speech 5.0 470M TurboCTC | 6.38% | n/a | no Mac number | n/a | n/a | not documented | MLX port of 4.0 only | Apache-2.0 |
| Voxtral Mini 3B (MLX) | Realtime 4B: 8.44% | n/a | 6.6x (M1 Max 8-bit) | 3.2–5 GB | n/a | not documented | mlx-audio | Apache-2.0 |
| Nemotron 3.5 Transcribe (34B MoE) | 5.33% (secondary) / NVIDIA 4.71% | 7.81% | ~500x (CoreML Lite, M5 Pro) | 19–35 GB MLX; 0.7–1.4 GB Lite | yes | "Context terms:" list (12.21 → 2.20 NE WER) | mlx-audio | OpenMDW-1.1 |
