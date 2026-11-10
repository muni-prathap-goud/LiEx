# Can one (or two) local models replace "Whisper → speaker embeddings → text LLM" on a 16 GB Mac Mini M4? (research notes, 2026-11-09)

Scope: open-weight audio-language ("omni" / audio LLM) models and joint STT+diarization models, judged on (1) transcript accuracy vs Whisper, (2) understanding/summarizing, (3) speed on Apple Silicon, (4) fully-offline Python-callable support on macOS, (5) fit in 16 GB unified memory. Sources are dated where the page states a date. "Inference" = my reasoning, not a sourced fact.

Short answer up front: as of November 2026, no single open audio-LLM that fits in 16 GB gives Whisper-class verbatim transcription with word timestamps, speaker labels, and an 8B-class text brain at the same time. The realistic "fewest models" design is **two models**: one speech model that outputs text (+ optionally timestamps and relative speaker labels) and one text LLM. Details and evidence below.

---

## Key question 1: Candidate audio-language models — size, ASR quality, long audio, diarization, license, and Apple Silicon support

### Takeaway
Apple Silicon support now exists for a surprising number of audio models (llama.cpp `libmtmd` and `mlx-audio` together cover Voxtral, Qwen2.5-Omni, Qwen3-Omni, Qwen3-ASR, Gemma 4 E2B/E4B, Ultravox, Qwen2-Audio, LFM-Audio, Granite Speech, VibeVoice-ASR, MOSS-Transcribe-Diarize), but the only omni models whose ASR beats Whisper-large-v3 (Qwen3-Omni, 30B-A3B) do not fit in 16 GB, and the ones that fit (Voxtral Mini 3B, Qwen2.5-Omni 3B/7B, Gemma 3n/4 E4B) are either worse than Whisper-large-v3 on average WER, lack timestamps/diarization, or cap audio at 30 s per clip.

### Cited Findings

**Runtime support matrix (what actually runs offline on a Mac today)**

- llama.cpp's official multimodal doc lists these audio-input models with GGUFs: Ultravox 0.5 (Llama 3.2 1B and Llama 3.1 8B), Qwen2-Audio and SeaLLM-Audio (note: "no pre-quantized GGUF this model, as they have very poor result"), Voxtral Mini 3B (`ggml-org/Voxtral-Mini-3B-2507-GGUF`), Qwen3-ASR 0.6B and 1.7B, Qwen2.5-Omni 3B and 7B ("audio input, vision input"), Qwen3-Omni 30B-A3B Instruct and Thinking, and Gemma 4 E2B and E4B (audio + vision). Gemma 3n and LFM2-Audio are not listed. The current page does not use the word "experimental." — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- An older mirror of the same doc said audio support "is highly experimental and may have reduced quality compared to vision models" (wording since removed upstream). — [mintlify mirror of llama.cpp multimodal doc](https://mintlify.com/ggml-org/llama.cpp/inference/multimodal)
- `mlx-audio` (Apple MLX, Python) STT table includes: Whisper, Distil-Whisper, Qwen3-ASR 0.6B/1.7B (+ Qwen3-ForcedAligner for word timing), Parakeet TDT v3 0.6B (word timestamps, `stream=True`), Voxtral Mini 3B, Voxtral Realtime 4B (streaming, `transcription_delay_ms`), VibeVoice-ASR (diarization, timestamps, hotwords, long-form up to 60 min), Granite Speech 5.0 2B and "plus" (speaker attribution, word timestamps), Nemotron 3.5 Transcribe (word timestamps, speaker attribution), Nemotron 3.5 ASR streaming 0.6B, MOSS-Transcribe-Diarize (timestamps + speaker labels), Canary, Moonshine, MMS. Audio-LLMs listed: Qwen2-Audio 7B (4-bit), LFM2.5-Audio 1.5B, LFM3-Audio 2B, Ming-3.0 Audio Tiny, MiMo-Audio 7B. Standalone diarization: Sortformer v1/v2.1 and Nemotron 3 Diarization (8 speakers). Qwen3-Omni and Gemma 3n are not in the README. — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md); repo: [Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio)
- Ollama's speech capability is text-to-speech only: "Speech models only generate speech: chat, completion, and embedding requests to them return a 400 error." Only Phonon (TTS) is named. — [Ollama docs: speech](https://docs.ollama.com/capabilities/speech); announced 2026-10-24 — [Ollama blog](https://ollama.com/blog/speech-models). A third-party blog claims Ollama has had audio input since v0.20 (April 2026) with Gemma 4; I could not confirm this in Ollama's own docs — [orcarouter blog (unverified)](https://www.orcarouter.ai/blog/lfm3-audio-2b-ollama-local-speech)
- Apple's Foundation Models framework is text-only; speech-to-text on macOS 26 is the separate `SpeechAnalyzer` / `SpeechTranscriber` API, so Apple's on-device stack is still "STT model → text LLM", not one audio model. — [Apple SpeechAnalyzer docs](https://developer.apple.com/documentation/speech/speechanalyzer.md); [Kodeco chapter: "Foundation Models only works on text"](https://www.kodeco.com/books/apple-foundation-models/v1.0/chapters/7-extending-an-app-with-foundation-models)

**Qwen3-Omni (Alibaba)**

- Qwen3-Omni-30B-A3B-Instruct: MoE, 30B total / 3B active (safetensors says 35B). ASR WER: LibriSpeech clean/other 1.22/2.48, Common Voice 15 en 5.94, Fleurs en 2.72, WenetSpeech meeting 5.89. Theoretical minimum BF16 GPU memory 78.85 GB for 15 s of video input. Apache-2.0. No speaker diarization is mentioned; the "speaker" option is the output voice. Thinking and Captioner variants are the same 30B-A3B size; there is no small Qwen3-Omni. — [Qwen3-Omni-30B-A3B-Instruct model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- A community MLX 4-bit conversion of Qwen3-Omni-30B-A3B is 17.2 GB on disk, "supports text-only inference," and audio works only via a "really hacky" workaround that runs the PyTorch audio encoder separately. — [pherber3/Qwen3-Omni-30B-A3B-Instruct-4bit-mlx (mirror)](https://hug-proxy.pages.dev/pherber3/Qwen3-Omni-30B-A3B-Instruct-4bit-mlx)
- A community OpenAI-compatible server wraps mlx-vlm for Qwen3-Omni on Apple Silicon (text output only) and recommends ~32 GB+ unified memory for the 4-bit model (search-snippet evidence; the GitHub page returned 404 when fetched). — [kiarina/mlx-qwen3-omni-server (mirror)](https://github-users.yhajoa.workers.dev/kiarina/mlx-qwen3-omni-server)
- llama.cpp lists Qwen3-Omni 30B-A3B GGUFs (audio + vision). — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)

**Qwen2.5-Omni (3B, 7B)**

- Official ASR WER (Whisper-large-v3 / Omni-7B / Omni-3B): LibriSpeech test-clean 1.8 / 1.8 / 2.2, test-other 3.6 / 3.4 / 4.5; Common Voice 15 en 9.3 / 7.6 / 9.1; Fleurs en 4.1 / 4.1 / 5.4. Theoretical BF16 memory (15 s input): 3B 18.38 GB, 7B 31.11 GB ("actual memory usage is typically at least 1.2 times higher"). Apache-2.0. Max audio length not stated. — [Qwen2.5-Omni-7B model card](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)
- GGUFs exist and llama.cpp lists both sizes as supported with audio input. — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md); [Mungert/Qwen2.5-Omni-3B-GGUF (mirror)](https://hf-mirror.492719920.workers.dev/Mungert/Qwen2.5-Omni-3B-GGUF)
- I found no measured transcription-quality or speed numbers for Qwen2.5-Omni audio through llama.cpp on a Mac. — (gap; see below)

**Qwen3-ASR (dedicated ASR distilled from Qwen3-Omni)**

- Qwen3-ASR-1.7B (~2B params) and 0.6B; "built on the foundation model Qwen3-Omni"; tech report arXiv 2601.21337 (Jan 2026). English WER, Whisper-large-v3 vs Qwen3-ASR-1.7B: LibriSpeech clean 1.51 vs 1.63, other 3.97 vs 3.38; GigaSpeech 9.76 vs 8.45; CommonVoice-en 9.90 vs 7.39; Fleurs-en 4.08 vs 3.35; Tedlium 6.84 vs 4.50; VoxPopuli 12.05 vs 9.15. Accented English dialog 21.30 vs 16.07. Timestamps need the separate Qwen3-ForcedAligner-0.6B (up to 5 min of speech). Streaming only via vLLM. Apache-2.0. — [Qwen3-ASR-1.7B model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- Runs on Apple Silicon via mlx-audio and via llama.cpp GGUF (0.6B, 1.7B). — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md); [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md); [mlx-qwen3-asr on PyPI](https://pypi.org/project/mlx-qwen3-asr/)

**Mistral Voxtral**

- Voxtral-Mini-3B-2507: 32k context; transcription up to 30 min of audio, understanding up to 40 min; ~9.5 GB GPU RAM in bf16; Open ASR leaderboard mean WER 7.05, AMI 16.3, RTFx 109.86; Apache-2.0. Diarization, timestamps and hallucination are not mentioned on the card. — [Voxtral-Mini-3B-2507 model card](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
- Apple Silicon: official GGUF in llama.cpp (`ggml-org/Voxtral-Mini-3B-2507-GGUF`); MLX via `mlx-voxtral` (Python 3.11+) and via mlx-audio; community MLX 8-bit build ~5 GB. — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md); [mlx-voxtral on PyPI](https://pypi.org/project/mlx-voxtral/); [Aayush9029/voxtral-mini-3b-8bit](https://huggingface.co/Aayush9029/voxtral-mini-3b-8bit)
- Voxtral Realtime (4B, streaming STT, int4/fp16) is in mlx-audio. — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md)
- Voxtral Small 24B exists as an MLX 8-bit build (~24 GB class), which cannot fit 16 GB. — [MarkusKaemmerer/Voxtral-Small-24B-2507-8bit-dense-encoder](https://huggingface.co/MarkusKaemmerer/Voxtral-Small-24B-2507-8bit-dense-encoder)

**Google Gemma 3n and Gemma 4 (E2B/E4B)**

- Gemma 3n E4B: raw 8B params, "effective size of 2B and 4B"; audio encoded at 6.25 tokens/s; tasks: speech transcription and translation; no ASR benchmark numbers on the card; Gemma license (gated). — [gemma-3n-E4B-it model card](https://huggingface.co/google/gemma-3n-E4B-it)
- Google's Gemma audio guide: "Audio supports a maximum length of 30 seconds"; Gemma 4 uses 25 tokens per second of audio (Gemma 3n 6.25). — [ai.google.dev Gemma audio understanding](https://ai.google.dev/gemma/docs/capabilities/audio)
- Gemma 3n had day-0 MLX support for all three modalities via mlx-vlm (audio transcription command given). — [Hugging Face Gemma 3n launch post](https://huggingface.co/blog/gemma3n); Simon Willison confirmed mlx-vlm transcribed a WAV correctly, while Ollama did not support audio input (2025-06-26). — [simonwillison.net](https://simonwillison.net/2025/Jun/26/gemma-3n/)
- Gemma 4 technical report: E4B shows ~12% relative transcription gain over Gemma 3n E4B with a 78% smaller on-disk audio encoder. — [Gemma 4 Technical Report (arXiv 2607.02770)](https://arxiv.org/pdf/2607.02770). Gemma 4 E2B/E4B GGUFs with audio are listed by llama.cpp. — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md). A community TED-LIUM 3 WER of 6.39 raw / 5.70 normalized for E4B is reported but column assignment was ambiguous (unverified). — [huckiyang/gemma-4-public-bench-eval](https://huggingface.co/datasets/huckiyang/gemma-4-public-bench-eval)

**Microsoft Phi-4-multimodal**

- Open ASR leaderboard: avg WER 6.02 (rank 4), RTFx 151.1, Conformer encoder + LLM decoder. — [Open ASR Leaderboard paper (arXiv 2510.06961v3)](https://arxiv.org/html/2510.06961v3)
- Apple Silicon: the MLX conversions are "Phase 1, vision-only, audio deferred." Only an ONNX "audio-to-text carve-out" for `onnx-asr` exists (transcription only; the encoder stays full precision "because quantizing it degrades transcription badly"). No MLX/llama.cpp audio path found. — [Ferox-AI/Phi-4-multimodal-instruct-mlx-4bit](https://huggingface.co/Ferox-AI/Phi-4-multimodal-instruct-mlx-4bit); [OpenVoiceOS/phi-4-multimodal-asr-onnx](https://huggingface.co/OpenVoiceOS/phi-4-multimodal-asr-onnx)

**IBM Granite Speech**

- Open ASR leaderboard: Granite Speech 3.3 8B avg WER 5.74 (rank 2, RTFx 145.42); 3.3 2B avg 6.00 (rank 3, RTFx 259.57). — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v3). Later snapshot (secondary) lists Granite Speech 4.1 2B at 5.33% and Granite 4.0 1B at 5.52%. — [benchmarklist.com Open ASR snapshot](https://benchmarklist.com/benchmarks/open_asr_leaderboard/)
- `granite-speech-4.1-2b-plus` does speaker-attributed transcription (`prompt_mode="speaker_attributed"`) and word timestamps (`prompt_mode="word_timestamps"`). The official CLI/Python package runs on GGUF through llama.cpp (`brew install llama.cpp`), default quant Q4_K_M, official GGUF repos `ibm-granite/granite-speech-4.1-2b-GGUF` and `...-plus-GGUF`. Max audio defaults to 4 hours. "Streaming: not implemented yet." Apache-2.0. — [ibm-granite/granite-speech GitHub](https://github.com/ibm-granite/granite-speech)
- Output format of the Plus model: `[Speaker N]` labels and per-word end-time tags in centiseconds that roll over every 10 s (secondary source; the HF model card returned HTTP 401 when fetched). IBM's October 21, 2026 update reports a 7% drop in word diarization error rate / speaker-attributed WER. — [explainx.ai on Granite Speech 5.0 (secondary)](https://explainx.ai/blog/ibm-granite-speech-5-0-2b-apache-open-asr-leaderboard-turbo-ctc-multilingual-diarization-2026)

**Kyutai STT**

- `kyutai/stt-2.6b-en`: ~2.6B params, streaming with a 2.5 s delay, Open ASR mean WER 6.4, AMI 12.17, CC-BY 4.0. No speaker diarization is mentioned on the card; example uses CUDA, no MLX mention. — [kyutai/stt-2.6b-en model card](https://huggingface.co/kyutai/stt-2.6b-en)

**Ultravox, Qwen2-Audio**

- Ultravox 0.5 GGUFs (Llama 3.2 1B, Llama 3.1 8B) run in llama.cpp. Qwen2-Audio is supported but llama.cpp provides no pre-quantized GGUF "as they have very poor result." — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Nexa's OmniAudio-2.6B (Gemma-2-2B + Whisper-turbo encoder, GGUF) reports 35.23 tok/s FP16 on a 2024 Mac Mini M4 Pro, vs Qwen2-Audio-7B at 6.38 tok/s under Transformers (vendor numbers). — [NexaAI/OmniAudio-2.6B](https://huggingface.co/NexaAI/OmniAudio-2.6B)

**MiniCPM-o, Step-Audio 2, Kimi-Audio, GLM-4-Voice, Baichuan-Audio**

- MiniCPM-o 4.5 (~9B): the model card lists llama.cpp/Ollama/GGUF/int4 among end-side options; a community fork `llama.cpp-omni` suggests a 16 GB Mac for Q4_K_M/Q8_0; a community MLX 4-bit build lists ~10 GB free RAM for full multimodal. These are forks/conversions, not upstream llama.cpp or mlx-vlm. — [openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5); [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)
- Step-Audio 2: only a token-to-wav codec piece appears in mlx-audio-swift; no full inference on Apple Silicon found. Kimi-Audio, GLM-4-Voice, Baichuan-Audio: no llama.cpp or MLX support found. — [Blaizzy/mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift)

### Inferences
- Memory fit at 4-bit (my estimates from the sourced sizes): Qwen3-Omni 30B-A3B ≈ 17.2 GB weights → does not fit 16 GB. Qwen2.5-Omni-7B Q4 ≈ 5–6 GB + audio encoder → fits. Voxtral Mini 3B 8-bit ≈ 5 GB, 4-bit ≈ 3 GB → fits. Granite 4.1 2B plus Q4_K_M ≈ 1.5–2 GB → fits. Qwen3-ASR 1.7B 8-bit ≈ 2 GB → fits. Gemma 4 E4B Q4 ≈ 3–4 GB → fits but 30 s clip cap.
- The only omni models with ASR clearly better than Whisper-large-v3 (Qwen3-Omni) are too big; the distilled Qwen3-ASR captures that ASR quality in 0.6B/1.7B but drops the "understanding" half, so it is an STT replacement, not an LLM replacement.
- Voxtral Mini 3B is the only sub-16 GB model that does both transcription (30 min) and understanding with official llama.cpp and MLX support, but its average WER (7.05) is above Whisper-large-v3's (6.43 long-form / 7.44 short-form, see Q3) and far above Granite/Parakeet/Qwen3-ASR, and the card gives no word timestamps or speaker output, both of which the current app design needs.

### Gaps
- No official Qwen3-Omni memory figure for Apple Silicon; the ~32 GB recommendation is from a community server README seen only via search snippet.
- No measured ASR quality or speed for Qwen2.5-Omni or Gemma 4 E4B audio through llama.cpp on a Mac.
- Granite Speech Hugging Face model cards were gated (HTTP 401); speaker-attribution metrics come from IBM-reported numbers via secondary pages.
- Gemma 3n: official card gives no ASR WER; the 30 s cap is from Google's generic Gemma audio page, which does not say explicitly whether it applies to 3n and 4 identically.

---

## Key question 2: Speed on Apple Silicon (RTF / seconds per minute) and streaming

### Takeaway
Dedicated encoder models are 10–100x faster than LLM-decoder models on the same hardware; on Apple Silicon, Parakeet (~110x real-time CoreML on M4 Pro) and Qwen3-ASR (~22–30x on M4 Max in MLX) are fast, Voxtral Mini is ~7–8x real-time (M5 Pro), and VibeVoice-ASR needs ~9 minutes per hour of audio plus tens of GB of RAM at long form. True token-level streaming exists for Kyutai, Voxtral Realtime, Nemotron 3.5 ASR streaming, Parakeet; Qwen3-ASR streams only on vLLM; Granite Speech has no streaming.

### Cited Findings
- Open ASR leaderboard paper: "Conformer encoders paired with LLM decoders achieve the best average WER but are slower"; CTC/TDT decoders are "significantly" faster. RTFx (higher = faster, GPU): Parakeet TDT 0.6B v2 3386, v3 3332; Granite 3.3 2B 259; Phi-4-mm 151; Whisper large-v3 145.5; Voxtral Mini 3B 109.9. — [arXiv 2510.06961v3](https://arxiv.org/html/2510.06961v3)
- Qwen3-ASR in MLX on an M4 Max: ~30x real-time for 1.7B 8-bit, ~22x for 0.6B 8-bit, on a 37-minute meeting recording. — [mlx-qwen3-asr (PyPI)](https://pypi.org/project/mlx-qwen3-asr/)
- Vendor benchmark (speech-swift/Soniqo, LibriSpeech test-clean, Apple Silicon): Qwen3-ASR 0.6B 5-bit WER 1.74, RTF 0.014 (70.5x); WhisperKit large-v3-turbo FP16 WER 1.71, RTF 0.084 (11.9x); Qwen3-ASR 1.7B 5-bit WER 1.32. — [soniqo.audio Qwen3-ASR vs Whisper](https://soniqo.audio/benchmarks/qwen3-asr-vs-whisper)
- Voxtral Mini FP16 in MLX: mean RTF 0.1305 on English FLEURS read speech on an Apple M5 Pro (≈7.8 s per minute of audio, my arithmetic); the page notes it is read speech, not conversational audio. — [soniqo.audio Voxtral guide](https://soniqo.audio/guides/voxtral)
- Parakeet TDT 0.6B v3 CoreML (FluidAudio): ~110x real-time on M4 Pro in batch mode. — [FluidInference/parakeet-tdt-0.6b-v3-coreml](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml); via MLX on M1 Max: ~52.7x. — [vllm-mlx audio benchmarks](https://vllm-mlx.is-a.dev/benchmarks/audio/)
- VibeVoice-ASR 4-bit MLX on a 128 GB M5 Max: 60 min of audio in 524.79 s (prompt 26,615 tokens at 50.7 tok/s, generation 20,248 tokens at 38.6 tok/s); reported peak memory 30.44 GB, Activity Monitor showed ~61.5 GB during prefill and ~18 GB during generation. — [Simon Willison, 2026-04-27](https://simonwillison.net/2026/Apr/27/vibevoice/)
- Streaming: Kyutai STT 2.6B streams with 2.5 s delay — [kyutai/stt-2.6b-en](https://huggingface.co/kyutai/stt-2.6b-en); Voxtral Realtime, Nemotron 3.5 ASR streaming 0.6B (cache-aware), Nemotron Unified ASR (160 ms–2.08 s latency), Parakeet `stream=True`, VibeVoice-ASR chunk streaming are listed in mlx-audio — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md); Qwen3-ASR streaming "only with the vLLM backend" — [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B); Granite Speech "streaming not implemented" — [granite-speech GitHub](https://github.com/ibm-granite/granite-speech)
- Local text LLM baseline for comparison (project's own measurement, not web): llama3.1:8b writes ~21 tokens/s on this M4; a cold load adds ~4 s. — (CLAUDE.md decision #14, project file; no URL)

### Inferences
- For 10 s live chunks, any model at 7x real-time or faster adds under ~1.5 s per chunk, so Voxtral Mini, Qwen3-ASR, Parakeet, Whisper small.en all meet the "1–3 s" target; VibeVoice-ASR at ~9 min/hour (≈7x) might also, but its prefill memory on long input rules it out for 16 GB except on short chunks.
- No Apple Silicon RTF data exists for Qwen2.5-Omni, Qwen3-Omni, Gemma 4 or Ultravox audio paths in llama.cpp; expect LLM-decoder speed (roughly 20–40 tok/s for 3–8B class) and one token per few words, so a 10 s chunk would take ~1–3 s to decode — acceptable but unverified.

### Gaps
- No M4 (non-Pro/Max) measurements for any audio LLM; all figures are M4 Pro/Max, M5 Pro/Max, or M1 Max. The base M4 with 16 GB has lower memory bandwidth, so expect slower numbers.
- No independent (non-vendor) Apple Silicon benchmark for Voxtral or Qwen3-ASR.

---

## Key question 3: Quality trade-off — omni/audio-LLM transcription vs dedicated ASR (verbatim, names, hallucination)

### Takeaway
LLM-decoder ASR models that are *trained for ASR* (Canary-Qwen, Granite Speech, Phi-4-mm, Qwen3-ASR) now beat Whisper-large-v3 on average English WER; general-purpose omni/chat audio models that fit 16 GB (Voxtral Mini, Qwen2.5-Omni 3B, Ultravox, Qwen2-Audio) do not clearly beat it, and on long-form audio Whisper-large-v3 is still the best open model. I found no controlled 2025–2026 study of audio-LLM hallucination on silence or of custom-vocabulary accuracy vs Whisper.

### Cited Findings
- Open ASR Leaderboard (Oct 2025 paper): avg English WER — Canary-Qwen 2.5B 5.63 (LLM decoder), Granite 3.3 8B 5.74, Granite 3.3 2B 6.00, Phi-4-mm 6.02, Parakeet TDT 0.6B v2 6.05, Parakeet v3 6.32, Voxtral Mini 3B 7.05 (rank 16), Whisper large-v3 7.44 (rank 25). Hallucination is not discussed. — [arXiv 2510.06961v3](https://arxiv.org/html/2510.06961v3)
- Open ASR Leaderboard blog (2025-11-21): on the long-form track, "closed-source systems still lead"; among open models "Whisper Large v3 performs best" (WER 6.43, RTFx 68.56) vs Parakeet CTC 1.1B (WER 6.68, RTFx 2793.75). — [Hugging Face blog](https://huggingface.co/blog/open-asr-leaderboard)
- Meeting-style (AMI) WER from model cards: Voxtral Mini 3B 16.3 — [Voxtral card](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507); Kyutai STT 2.6B en 12.17 — [Kyutai card](https://huggingface.co/kyutai/stt-2.6b-en). (Whisper-large-v3's AMI cell was not found in a primary source; see Gaps.)
- Qwen3-ASR-1.7B vs Whisper-large-v3 on noisy/meeting sets: WenetSpeech meeting (Chinese) 5.88 vs 19.11; accented English dialog 16.07 vs 21.30. — [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- Qwen2.5-Omni-7B vs Whisper-large-v3: Common Voice en 7.6 vs 9.3; LibriSpeech test-other 3.4 vs 3.6; the 3B is worse than Whisper on LibriSpeech (4.5 vs 3.6) and Fleurs en (5.4 vs 4.1). — [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)
- Whisper hallucination on non-speech audio is well documented: most common invented outputs are "thank you" (24.76%), "thanks for watching" (10.32%), "thank you for watching" (2.58%); worst on long-form audio with long silences (from a 2025 paper surfaced in search; see [arXiv 2502.12414 "Lost in Transcription, Found in Distribution Shift"](https://arxiv.org/pdf/2502.12414), which classifies Whisper-family hallucinations — exact attribution of the percentages to this paper is not verified).
- Audio-LLM silence behaviour is anecdotal only: one blog says GPT-4o fabricates on silence "far less often than Whisper, and never in infinite loops" — [hyperdev.matsuoka.com](https://hyperdev.matsuoka.com/p/when-ai-fills-the-silence); GDELT reports a Gemini transcript of silence that "generated an entire fake economics lecture" — [GDELT blog](https://blog.gdeltproject.org/from-lsms-to-lmms-for-asr-evaluating-geminis-performance-at-transcribing-an-evening-news-broadcast). Neither is a local open model.
- Custom vocabulary: VibeVoice-ASR accepts "customized hotwords to improve recognition of names and technical terms" — [microsoft/VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR); Granite Speech 5.0 lists "keyword biasing" and Ming-3.0 ASR "hotwords" — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md). Qwen3-ASR and Voxtral cards do not mention hotword/name biasing.
- MOSS-Transcribe-Diarize card warns the model "can emit malformed or overlapping timestamps and can miss speakers" — an example of LLM-decoder structured output being less reliable than a CTC/TDT decoder. — [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)

### Inferences
- "ASR-trained LLM decoder" (Qwen3-ASR, Granite, Canary-Qwen) ≠ "chat omni model used for ASR" (Voxtral Mini, Qwen2.5-Omni, Ultravox). The first group is a credible Whisper replacement; the second is not yet, at 16 GB.
- The project's current model is Whisper `small.en`, not large-v3. Whisper small.en's WER is materially higher than large-v3 (not sourced here), so Qwen3-ASR 1.7B or Granite 4.1 2B would likely be an accuracy *upgrade* at similar or lower memory, independent of the omni question.
- The app's existing noise-phrase filter ("Thanks for watching!", "you") is a Whisper-specific workaround; a different STT model would need its own filter list, built from testing.

### Gaps
- No primary source for Whisper-large-v3's per-dataset AMI / Earnings-22 WER on the leaderboard (the paper table shows only averages; the HF leaderboard space was not fetched).
- No controlled benchmark of local audio LLMs on silence/noise hallucination or on proper-name accuracy vs Whisper.
- No data on Whisper `small.en` vs these models (the leaderboard covers large-v3 and turbo).

---

## Key question 4: Speaker-attributed models — anything that outputs "Speaker A: … Speaker B: …" from audio?

### Takeaway
Yes, several open models now do joint ASR + speaker labels in one pass and run on a Mac: Granite Speech 4.1 2B Plus (official llama.cpp GGUF, `[Speaker N]` + word times, no streaming), MOSS-Transcribe-Diarize 0.9B (`[start][S01] text [end]`, CoreML/ONNX ports), VibeVoice-ASR (best quality, up to 60 min, MLX 4-bit 5.7 GB but heavy prefill memory), and Nemotron 3.5 Transcribe 30B-A4B (too big for 16 GB). All give *relative* labels per input, which breaks across independent 10 s chunks.

### Cited Findings
- Granite Speech 4.1 2B Plus: `prompt_mode="speaker_attributed"` returns speaker tags per segment; `prompt_mode="word_timestamps"` returns word timing; "Speaker turns don't include intra-window timing"; runs on GGUF via llama.cpp (Q4_K_M default); 4 h default cap; streaming not implemented; Apache-2.0. — [ibm-granite/granite-speech](https://github.com/ibm-granite/granite-speech)
- MOSS-Transcribe-Diarize: 908,513,280 params (Whisper-medium-style encoder ~312M + 28-layer Qwen3 decoder ~596M), Apache 2.0; output `[start_time][Sxx]text[end_time]`; "Speaker labels are relative labels within the input audio"; needs `trust_remote_code`; can emit malformed timestamps or miss speakers. — [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize); CoreML INT8/FP16 and ONNX ports exist — [aufklarer/MOSS-Transcribe-Diarize-0.9B-CoreML-INT8](https://huggingface.co/aufklarer/MOSS-Transcribe-Diarize-0.9B-CoreML-INT8); listed in mlx-audio — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md)
- VibeVoice-ASR (Microsoft, MIT): "accepts up to 60 minutes of continuous audio input within 64K token length"; joint Who/When/What output; 50+ languages; hotwords. — [microsoft/VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR). Tech report says it beat WhisperX and Emilia on DER and WER across public multi-speaker meeting datasets and "achieves the lowest error rate in 8 out of 16 settings." — [arXiv 2601.18184](https://www.arxiv.org/pdf/2601.18184). On a Mac via mlx-audio it output `speaker_id` per segment but split one host into two speakers (intro vs sponsor read). — [Simon Willison](https://simonwillison.net/2026/Apr/27/vibevoice/). Streaming 1.5B/7B variants and a CPU `VibeASR.cpp` exist — [microsoft/VibeASR.cpp](https://github.com/microsoft/VibeASR.cpp); [aiweekly (secondary)](https://aiweekly.co/alerts/vibevoice-asr-ships-15b-and-7b-open-weights-for-streaming-speaker-attributed)
- Nemotron 3.5 Transcribe 30B-A4B: speaker attribution in 13 of 40 languages, up to 8 speakers; "Speaker labels distinguish voices within a recording; they do not establish people's identities"; reference setup a single H100 80 GB; in mlx-audio. — [The New Stack (secondary)](https://thenewstack.io/nvidia-nemotron-promptable-transcription/); [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md)
- Nemotron 3 Diarization: 100M-param open-weight diarization-only model, up to 8 speakers, single pass, paired with a separate ASR model (e.g., Parakeet TDT 0.6B v3). — [notes.nicolasdeville.com (secondary)](https://notes.nicolasdeville.com/ai/nemotron-diarization/); in mlx-audio alongside Sortformer v1/v2.1 (streaming, 4 speakers). — [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md)
- pyannote Community-1: open diarization model, CC-BY-4.0, diarization-only. — [pyannote.ai Community-1](https://pyannote.ai/blog/community-1)
- SpeakerLM (AAAI 2026): a "unified multimodal LLM that jointly performs SD and ASR in an end-to-end manner" (research; no Apple Silicon runtime found). — [arXiv 2508.06372](https://arxiv.org/pdf/2508.06372v2)
- Kyutai STT: no speaker labels on the card. "WhisperD" / "diarization-conditioned Whisper": no results found. — [kyutai/stt-2.6b-en](https://huggingface.co/kyutai/stt-2.6b-en)
- Qwen3-Omni and Voxtral cards do not mention diarization. — [Qwen3-Omni card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct); [Voxtral card](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)

### Inferences
- All joint models label speakers relative to the audio they see. In the app's live pipeline (VAD-cut chunks of ≤10 s), "Speaker 1" in chunk 7 and "Speaker 1" in chunk 8 need not be the same person. Consistent names across a whole meeting still need either (a) a post-meeting pass over the full recording (VibeVoice-ASR / Granite Plus on the saved audio), or (b) a speaker-embedding model to link chunk-level labels — which is the "extra model" the question hoped to remove.
- Because the app already lets the user hand-tag speakers, the cheapest win is a post-meeting speaker pass on the stored audio with Granite 4.1 2B Plus (small, official GGUF) and then map labels to names by hand once per speaker.

### Gaps
- No DER/WER numbers on AMI for Granite 4.1 2B Plus or MOSS-Transcribe-Diarize from a primary source.
- VibeVoice-ASR memory on a 16 GB Mac for short (≤10 min) inputs is unknown; only the 60-min, 128 GB run is documented.
- Nemotron 3.5 Transcribe license and Apple Silicon memory not confirmed from the model card (the card was not fetched).

---

## Key question 5: Architecture recommendation for 16 GB — compare (a) Whisper + embeddings + text LLM, (b) one omni model, (c) STT + omni/LLM, (d) joint STT+diarization + text LLM

### Takeaway
On a 16 GB M4 today, the best "fewest models" design is **two resident models: an ASR-trained LLM-decoder speech model (Qwen3-ASR 1.7B for accuracy + speed, or Granite Speech 4.1 2B Plus if you want speaker labels and word timestamps from the same model) plus the existing 8B text LLM**. A single omni model (b) is not recommended: the ones that fit are worse at transcription than Whisper-large-v3 and have no timestamps/speakers; the one that is better (Qwen3-Omni) needs ~17 GB of weights alone.

### Cited Findings (memory and capability facts used in the comparison)
- Qwen3-Omni 4-bit MLX weights 17.2 GB, text-only in MLX. — [pherber3 MLX card](https://hug-proxy.pages.dev/pherber3/Qwen3-Omni-30B-A3B-Instruct-4bit-mlx)
- Voxtral Mini 3B: 30 min transcription / 40 min understanding in one model; ~9.5 GB bf16 (≈5 GB at 8-bit MLX); avg WER 7.05, AMI 16.3; no timestamps/diarization documented. — [Voxtral card](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507); [8-bit MLX build](https://huggingface.co/Aayush9029/voxtral-mini-3b-8bit)
- Qwen3-ASR 1.7B: better than Whisper-large-v3 on 6 of 7 English sets; timestamps via a 0.6B aligner; MLX and GGUF available; Apache-2.0. — [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B); [llama.cpp docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Granite 4.1 2B Plus: speaker labels + word timestamps in one 2B model; official GGUF; Granite 3.3 2B avg WER 6.00 (3.3 generation) and 4.1 2B 5.33 (secondary snapshot). — [granite-speech GitHub](https://github.com/ibm-granite/granite-speech); [arXiv 2510.06961v3](https://arxiv.org/html/2510.06961v3); [benchmarklist (secondary)](https://benchmarklist.com/benchmarks/open_asr_leaderboard/)
- VibeVoice-ASR MLX 4-bit weights 5.71 GB but ~18 GB during generation and ~61 GB during prefill on 60 min input. — [Simon Willison](https://simonwillison.net/2026/Apr/27/vibevoice/)
- Gemma 4 E4B: audio capped at 30 s per clip, 25 tokens/s of audio. — [Google Gemma audio guide](https://ai.google.dev/gemma/docs/capabilities/audio)
- Local text LLM at 8B Q4 (llama3.1:8b) ≈ 5 GB; Ollama keeps it loaded with `OLLAMA_KEEP_ALIVE`. — (project CLAUDE.md, decision #14; no URL)
- Parakeet TDT 0.6B v3 ~110x real-time on M4 Pro (CoreML) with word timestamps and streaming, English + 24 languages. — [FluidInference parakeet-tdt-0.6b-v3-coreml](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml); [mlx-audio README](https://cdn.jsdelivr.net/gh/blaizzy/mlx-audio@main/README.md)

### Inferences (the comparison)

| Option | Resident models | Approx. RAM (weights, 4–8 bit) | Transcript quality | Speakers | Timestamps | Explain/summarize quality | Verdict for 16 GB M4 |
|---|---|---|---|---|---|---|---|
| (a) Current: Whisper small.en + (planned) speaker embeddings + llama3.1:8b | 3 | ~0.5 + ~0.1–0.5 + ~5 GB | Whisper small.en (below large-v3) | needs embeddings + clustering code | word-level, native | 8B LLM, good | Works; most moving parts |
| (b) One omni model | 1 | Voxtral Mini 3–5 GB; Qwen2.5-Omni-7B ~6 GB; Qwen3-Omni 17 GB (no fit) | Voxtral avg WER 7.05 / AMI 16.3 (worse than large-v3); Qwen2.5-Omni-7B ≈ large-v3; Gemma 4 E4B 30 s cap | none documented | none documented (Voxtral/Qwen2.5-Omni) → the app's sentence cutter cannot work as designed | 3B–7B LLM, weaker than 8B for explanations; Voxtral is Mistral-3B class | Not recommended today |
| (c) STT + LLM (2 models) | 2 | Qwen3-ASR 1.7B ~2 GB (+0.6B aligner) or Parakeet 0.6B ~1 GB, + 8B LLM ~5 GB | Qwen3-ASR beats large-v3 on most English sets; Parakeet v3 avg 6.32 | none (hand-tag as today) | aligner (Qwen3) or native (Parakeet) | 8B LLM | Best accuracy per GB; simplest; speakers stay manual |
| (d) Joint STT+speaker + LLM (2 models) | 2 | Granite 4.1 2B Plus ~2 GB or MOSS 0.9B ~1 GB, + 8B LLM ~5 GB | Granite 2B class avg WER ~5.3–6.0 | relative `[Speaker N]` per input; consistent only within one audio input | Granite: word end-times; MOSS: segment times | 8B LLM | Best for post-meeting speaker pass; live chunking breaks label consistency; Granite has no streaming |

- Keeping two models resident (~7–8 GB) leaves ~8 GB for macOS, Postgres, FastAPI, KV cache and Whisper/aligner buffers; three or more LLM-decoder audio models resident at once would be tight on 16 GB.
- A practical hybrid of (c)+(d): live = Qwen3-ASR or Parakeet (fast, timestamps, chunk-friendly); on Stop = one pass of Granite 4.1 2B Plus (or VibeVoice-ASR if memory allows for the file length) over the saved audio to add speaker labels, then the existing summary step. That is still only two or three small models, none of them a separate embedding model.
- If the goal is "fewest models" above all, option (c) with Qwen3-ASR 1.7B + the 8B LLM is the minimum that does not lose quality; dropping to one model (Voxtral Mini) would lower transcript accuracy, remove word timestamps (breaks `sentence.py` design), and replace the 8B explainer with a 3B one.
- Whisper `small.en` → Qwen3-ASR 1.7B or Parakeet v3 is an accuracy upgrade worth testing even if nothing else changes; both have Python MLX paths (`mlx-audio`) and Qwen3-ASR has GGUF in llama.cpp.

### Gaps
- No source compares Whisper `small.en` directly with Qwen3-ASR 0.6B/1.7B or Granite 2B; the "upgrade" claim is inferred from large-v3 comparisons.
- Peak RAM for Granite 4.1 2B Plus and Qwen3-ASR on 10 s chunks in MLX/llama.cpp is not published; needs a local test.
- Whether llama.cpp's Qwen3-ASR GGUF path returns word timestamps (vs needing the aligner) is not documented.

---

## Key question 6: What do open-source local meeting apps use in 2026, and has any moved to audio LLMs?

### Takeaway
Every local meeting app found still uses the classic split — a dedicated STT model (Parakeet TDT v3 as the default, Whisper as the alternative, Apple Speech on macOS 26) plus a text LLM through Ollama/LM Studio — and none has moved to an audio LLM for transcription.

### Cited Findings
- Meetily: transcription runs on-device with Parakeet (default) or Whisper (tiny to large-v3), Metal on macOS; summaries via local Ollama or user-supplied cloud keys; Parakeet is described as ~4x faster than Whisper with 25 languages vs Whisper's 99; v0.4.0 around June 2026. — [Meetily review 2026 (dev.to)](https://dev.to/andrew-ooo/meetily-review-2026-privacy-first-ai-meeting-assistant-29h3); [knightli.com 2026-07-06](https://knightli.com/en/2026/07/06/meetily-local-ai-meeting-assistant/)
- Hyprnote was renamed Anarlog (MIT); its 1.4.16 changelog says users download Whisper, Parakeet, and local LLM models from Anarlog's own model host; a self-hosted roundup lists Parakeet V3 as its local STT and Ollama/LM Studio for local summaries; older Macs without a Neural Engine do not get Parakeet V3 acceleration. — [Anarlog changelog 1.4.16](https://anarlog.so/changelog/desktop/1.4.16/); [Anarlog self-hosted notetakers post](https://anarlog.so/blog/selfhosted-ai-notetakers)
- A review (checked 2026-10-24) says Anarlog's on-device transcription options are Soniqo models, Apple Speech on macOS 26, or a user-supplied whisper.cpp `.bin`. — [PromptQuorum Anarlog review](https://www.promptquorum.com/power-local-llm/anarlog-review)
- Apple's own path on macOS 26 is `SpeechAnalyzer`/`SpeechTranscriber` for STT and a text-only Foundation Model for summaries (e.g., the open-source swift-scribe app combines both). — [Apple SpeechAnalyzer](https://developer.apple.com/documentation/speech/speechanalyzer.md); [swift-scribe](https://awesome.ecosyste.ms/projects/github.com%2Ffluidinference%2Fswift-scribe)
- Soniqo / speech-swift (a Mac STT vendor) benchmarks Qwen3-ASR, Parakeet, Voxtral and Whisper side by side, i.e., LLM-decoder *ASR* models are entering Mac apps, but as STT engines, not as omni models. — [soniqo.audio benchmarks](https://soniqo.audio/benchmarks)

### Inferences
- The industry pattern in 2026 is "small fast ASR (often Parakeet/Qwen3-ASR/Apple Speech) + separate text LLM", which matches option (c)/(d) above and not option (b).

### Gaps
- No primary statement from Vibe, MacWhisper or Granola about their 2026 model choices was fetched; those were not covered by the searches run.
- Anarlog's current *default* STT model is not stated in a 2026-dated primary source.
