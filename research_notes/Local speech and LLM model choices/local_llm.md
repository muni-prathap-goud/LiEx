# Best local LLM for a Mac Mini M4 (16 GB) for explain / summarize / word-extract / speech-coach jobs

Research date: 2026-11-09. Hardware target: Mac Mini, Apple M4 (base), 16 GB unified memory, ~120 GB/s memory bandwidth. Current model: `llama3.1:8b` via Ollama (measured locally at ~21 tokens/s decode on this Mac, per the project CLAUDE.md decision #14).

Landscape change since the project started: two whole model generations shipped in 2026 that matter for this hardware. Qwen3.5 small models (0.8B/2B/4B/9B, Apache 2.0, March 2026) and Google Gemma 4 (E2B/E4B/12B/26B-A4B/31B, Apache 2.0, April–June 2026). Ollama also moved its Apple Silicon backend toward MLX (0.19, March 2026) but only for 32 GB+ Macs. Llama 3.1 8B is now two generations old and is no longer on the main faithfulness leaderboard.

---

## Key question 1: Candidate open-weight models (3B–14B, small MoE) that fit in ~6–9 GB at 4-bit

### Takeaway
For a 16 GB M4 the realistic shortlist is Qwen3.5-9B, Gemma 4 E4B, Gemma 4 12B, Qwen3-8B and Gemma 3 12B. All MoE models with "few active params" (Qwen3-30B-A3B, Qwen3.5-35B-A3B, Gemma 4 26B-A4B, Nemotron-3-Nano-30B-A3B) have 25–35B *total* parameters and need ~15–20 GB at 4-bit, so they do not fit next to Whisper on 16 GB. gpt-oss-20b technically runs (13 GB resident, ~18 tok/s) but leaves no room for anything else.

### Cited Findings

**Qwen3.5 small series (Alibaba, released 2 March 2026)**
- Four dense sizes, 0.8B / 2B / 4B / 9B, "native multimodal, improved architecture, scaled RL"; base and instruct versions released — [Qwen on X](https://x.com/Alibaba_Qwen/status/2028460046510965160); family timeline: flagship 397B-A17B 16 Feb 2026, mid-range (122B-A10B, 35B-A3B, 27B) 24 Feb, small (9B/4B/2B/0.8B) 2 Mar 2026 — [Wikipedia: Qwen](https://en.wikipedia.org/wiki/Qwen); [MarkTechPost 2026-03-02](https://www.marktechpost.com/2026/03/02/alibaba-just-released-qwen-3-5-small-models-a-family-of-0-8b-to-9b-parameters-built-for-on-device-applications/)
- Qwen3.5-9B: Apache-2.0; 262,144-token native context (YaRN to 1,010,000); 32 layers, hidden 4096; hybrid layout "8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))" (only 1 in 4 layers is full attention; attention layers use 16 Q heads / 4 KV heads, head dim 256); thinking mode **on by default**, turn off with `enable_thinking: False`; the Qwen3 `/think` `/nothink` soft switches are not supported; supports 201 languages; Safetensors shows ~10B params including the vision encoder — [HF: Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Qwen3.5-4B: 4B language params (5B with vision encoder), 262,144 context, Apache-2.0, same hybrid layout with hidden 2560, thinking on by default — [HF: Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- Official benchmark table (from the 9B model card, thinking mode), columns GPT-OSS-20B / Qwen3-30B-A3B-Thinking-2507 / **Qwen3.5-9B** / **Qwen3.5-4B**:
  - MMLU-Pro 74.8 / 80.9 / **82.5** / **79.1**
  - IFEval 88.2 / 88.9 / **91.5** / **89.8**
  - IFBench 65.1 / 51.5 / **64.5** / **59.2**
  - MultiChallenge 40.1 / 46.5 / **54.5** / **49.0**
  - AA-LCR (long context) 30.7 / 49.0 / **63.0** / **57.0**
  - LongBench v2 45.6 / 44.8 / **55.2** / **50.0**
  - BFCL-V4 (function calling) – / 42.4 / **66.1** / **50.3**
  - MMMLU (multilingual) 69.7 / 78.4 / **81.2** / **76.1**
  - WMT24++ (translation) 67.8 / 69.3 / **72.6** / **66.6**
  - GPQA Diamond 71.5 / 73.4 / **81.7** / **76.2** — [HF: Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Q4_K_M GGUF of Qwen 3.5 9B is ~6.6 GB; Qwen 3.5 4B ~2.5 GB; community-reported 20–40 tok/s on 16 GB Apple Silicon for the 9B (runtime not stated) — [InsiderLLM Mac guide (updated 2026-07-23)](https://insiderllm.com/guides/best-local-llms-mac-2026/)
- **Qwen3.6** exists only as 27B (22 Apr 2026) and 35B-A3B (16 Apr 2026); no 9B/4B Qwen3.6 was found — [localclaw Qwen3.6 deep dive](https://localclaw.io/blog/qwen3-6-deep-dive); the 27B Q4_K_M is ~16.8 GB (too big for 16 GB) — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/)

**Gemma 4 (Google DeepMind, 2 April 2026; 12B added 3 June 2026)**
- Sizes and specs (official model card): E2B 5.1B total / 2.3B effective, 128K ctx; **E4B 8B total / 4.5B effective, 128K ctx**; **12B 11.95B, 256K ctx**; 26B-A4B 25.2B total / 3.8B active, 256K ctx; 31B 30.7B dense, 256K ctx. All are **Apache 2.0**. All take text+image; E2B/E4B/12B also take **audio**. All support "configurable thinking" via a `<|think|>` token in the system prompt — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Release dates: four sizes 2 April 2026, 12B on 3 June 2026; license moved from "Gemma Terms of Use" to Apache 2.0 — [webscraft Gemma 4 review](https://webscraft.org/blog/gemma-4-povniy-oglyad-rozmiri-litsenziya-porivnyannya-z-gemma-3?lang=en); launch post — [Google blog: Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- Official instruction-tuned benchmarks, columns 31B / 26B-A4B / **12B** / **E4B** / E2B / Gemma 3 27B:
  - MMLU Pro 85.2 / 82.6 / **77.2** / **69.4** / 60.0 / 67.6
  - MMMLU (multilingual) 88.4 / 86.3 / **83.4** / **76.6** / 67.4 / 70.7
  - GPQA Diamond 84.3 / 82.3 / **78.8** / **58.6** / 43.4 / 42.4
  - BigBench Extra Hard 74.4 / 64.8 / **53.0** / **33.1** / 21.9 / 19.3
  - MRCR v2 8-needle 128k (long context) 66.4 / 44.1 / **43.4** / **25.4** / 19.1 / 13.5
  - IFEval is **not** reported on the model card — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Gemma 4 needs Ollama ≥ 0.20; the `gemma4` (e4b) Ollama file is 9.6 GB (quant level not stated in the article) — [webscraft M1 16 GB test (2026-04-11, upd. 2026-06-24)](https://webscraft.org/blog/gemma-4-na-m1-16-gb-realni-testi-kod-tekst-shvidkist?lang=en)
- Community claim: Gemma 4 12B QAT GGUF is about 6.7 GB; a 16 GB-VRAM laptop GPU ran 12B "UD Q6" at 19–21 t/s (24–31 t/s with MTP draft) and E4B UD Q8 at 35–38 t/s; the 12B at 131K context with q8_0 KV left ~1.5 GB free of 16 GB — [Level1Techs thread](https://forum.level1techs.com/t/gemma-4-12b-on-16gb-hardware-any-testers-here/251039?page=2) (anecdotal, not a Mac)
- Gemma 4 E4B Q4_K_M file ~4.5 GB, community range 25–40 tok/s on 16 GB Macs — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/)

**Qwen3 (April 2025 generation)**
- Qwen3 8B ~5–6 GB at Q4, Apache 2.0, widely recommended default for 8 GB-class setups — [HF blog: open models to run locally 2026](https://huggingface.co/blog/daya-shankar/open-source-llm-models-to-run-locally); Ollama `qwen3:8b` file is 5.2 GB — [webscraft M1 test](https://webscraft.org/blog/gemma-4-na-m1-16-gb-realni-testi-kod-tekst-shvidkist?lang=en)
- Qwen 3 14B Q4 ~9 GB, 15–30 tok/s listed only in the 24 GB tier — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/)

**Llama**
- Llama 3.1 8B Q4 ~4.5 GB, 25–40 tok/s community range on 16 GB Macs; Llama 3.2 3B ~2 GB, 25–35 tok/s — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/); on this exact Mac the project measured ~21 tok/s for llama3.1:8b via Ollama — project CLAUDE.md decision #14 (local measurement)
- Llama 3.1 8B and Llama 3.2 3B are **absent** from the current Vectara leaderboard — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)

**gpt-oss-20b (OpenAI, Aug 2025)**
- Ollama lists it at ~14 GB with 128K context — [OpenAI cookbook: gpt-oss with Ollama](https://developers.openai.com/cookbook/articles/gpt-oss/run-locally-ollama)
- Measured on a **Mac Mini M4 16 GB**: 7.34 s to first token, 17.84 tok/s, "nearly 22-second wait" on a longer prompt (non-Ollama runtime) — [Micro Center test](https://www.microcenter.com/site/mc-news/article/can-your-pc-run-gpt-oss-ai.aspx)
- On a 16 GB Mac mini M4: GGUF build ran at "RAM 13.05 / 16 GB, SWAP 0.04 / 1 GB"; the MLX MXFP4-Q8 build failed with "RAM 12.9 / 16 GB, SWAP 0.98 / 2 GB" — [mlx-lm issue #644](https://github.com/ml-explore/mlx-lm/issues/644)
- 9to5Mac on a 16 GB M4 MacBook Air with Ollama: a reply to "hello" took over five minutes; "your Mac may slow to a crawl" — [9to5Mac](https://9to5mac.com/?p=1013101)

**Mistral**
- ministral-3-3b-2512 / 3-8b-2512 / 3-14b-2512 (Dec 2025) score 24.2% / 21.7% / 19.4% hallucination on Vectara; mistral-small-2501 (24B) scores 5.1% but at 24B is too large for this box — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)

**Microsoft Phi**
- Phi-4-mini-instruct: 23.5% hallucination, average summary length 420 words (the longest on the board); Phi-4 (14B) 3.7% hallucination but only 80.7% answer rate — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)
- Phi-4-mini 3.8B, MIT license, ~1.9–2.5 GB at Q4, MMLU 67.3% — [vdf.ai SLM compare](https://vdf.ai/blog/best-small-language-models/); [IoT SLM CPU guide](https://iotdigitaltwinplm.com/slm-cpu-inference-models-compared-2026/)

**IBM Granite**
- granite-4.0-h-small 5.2% hallucination (but 32B-class); granite-3.3-8b-instruct 10.6% — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)
- Granite 4.2 3B and 8B: Apache 2.0, 128K context, 3B ~2.24 GB at Q4 — [pinggy 8 GB SLM guide](https://pinggy.io/blog/small_llms_that_fit_in_8gb_memory/)

**NVIDIA Nemotron**
- Nemotron-3-Nano-30B-A3B 9.6% hallucination (30B total, does not fit 16 GB) — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard); Nemotron 3 Nano 4B: 4.0B params, NVIDIA Open Model License, ~2.84 GB Q4, vendor-only benchmarks — [IoT SLM CPU guide](https://iotdigitaltwinplm.com/slm-cpu-inference-models-compared-2026/)

**SmolLM3-3B**
- IFEval 76.7%, ~2 GB at Q4 — [verifier.org](https://verifier.org/smollm3-alternatives) (secondary source)

**GLM / Kimi**
- zai-org/GLM-4.7-flash 9.3% hallucination, 91.6% answer rate — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard). No small Kimi model was found in this research.

**DeepSeek-R1 distills**
- DeepSeek-R1-Distill-Qwen-8B ~4.5 GB, 20–35 tok/s community range on 16 GB Macs — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/). Not on the Vectara board.

### Inferences
- Memory rule of thumb for 4-bit GGUF weights ≈ 0.55–0.6 GB per 1B params: 4B ≈ 2.5 GB, 8–9B ≈ 5–6.6 GB, 12B ≈ 6.7–7.5 GB, 14B ≈ 9 GB, 25–30B ≈ 15–18 GB. So on 16 GB with Whisper resident, 12B dense is the practical ceiling and MoE "A3B/A4B" models are out.
- Qwen3.5-9B's hybrid Gated-DeltaNet layout (3 of every 4 layers are linear-attention) means its KV cache grows much slower with context than Llama/Gemma dense models, which matters for 45-minute transcripts on 16 GB. (Inference from the architecture on the model card; no measured KV sizes found.)
- Qwen3.5 small models default to thinking mode. For Explain (needs first words <1 s) the project must pass `enable_thinking: false` (Ollama `think: false`), or latency will jump by tens of seconds (compare the Gemma 4 E4B/Qwen3 thinking timings in Q3 below).
- Gemma 4 E4B is the only candidate that also takes audio input, which could later let one model do STT-adjacent work; not relevant to v1 but worth noting.

### Gaps
- No official IFEval, RULER or summarization scores for any Gemma 4 size were found (model card omits IFEval).
- No measured tok/s on a **base M4 16 GB** for Qwen3.5-9B, Gemma 4 E4B or Gemma 4 12B; only community ranges and estimators.
- Llama 4: no sub-14B Llama 4 was found; Llama 4 Scout is a large MoE and was not evaluated here. No Llama 3.3-class small model exists.
- Qwen3.5-9B and Gemma 4 E4B/12B do not appear on the Vectara leaderboard (as of 22 Oct 2026), so their faithfulness is unmeasured there.

---

## Key question 2: Faithful summarization of long noisy transcripts, ESL explanation, grammar correction

### Takeaway
The best measured faithfulness among models that fit this Mac is Gemma 3 12B (4.4%) and Qwen3 8B (4.8%) on Vectara HHEM-2.3; the newer Qwen3.5 27B/35B-A3B siblings hallucinate roughly twice as much (12.1% / 10.5%), and Phi-4-mini and Ministral 3 are poor (19–24%). No 2025–2026 study benchmarks small open models on meeting summarization (QMSum/MeetingBank) or ESL explanation; the 2024 Dialpad study found small models mostly lose to large zero-shot models. For grammar correction, Gemma 2 > Llama 3 > Qwen 2.5 when fine-tuned (BEA 2025), and models under 3B are far below GPT-3.5-level on GEC.

### Cited Findings

**Faithfulness (Vectara Hallucination Leaderboard, updated 22 Oct 2026, HHEM-2.3, private set of 7,700+ articles 50 words–24K words)** — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard)
- Rows (hallucination rate / factual consistency / answer rate / avg summary words):
  - google/gemma-3-12b-it **4.4%** / 95.6% / 97.4% / 89.7
  - qwen/qwen3-8b **4.8%** / 95.2% / 99.9% / 83.6
  - google/gemma-4-26b-a4b-it 5.2% / 94.8% / 99.8% / 67.1
  - qwen/qwen3-14b 5.4% / 94.6% / 99.9% / 111.1
  - qwen/qwen3-4b 5.7% / 94.3% / 99.9% / 104.7
  - google/gemma-3-4b-it 6.4% / 93.6% / **67.3%** (refuses a third of the time) / 77.4
  - mistralai/ministral-8b-2410 7.4%; google/gemma-4-31b-it 7.4%; google/gemma-3-27b-it 7.4%
  - zai-org/GLM-4.7-flash 9.3%; nvidia/Nemotron-3-Nano-30B-A3B 9.6%
  - qwen/qwen3.5-35b-a3b **10.5%**; ibm-granite/granite-3.3-8b-instruct 10.6%; qwen/qwen3.5-27b **12.1%**
  - mistralai/ministral-3-14b-2512 19.4%; ministral-3-8b-2512 21.7%; microsoft/Phi-4-mini-instruct **23.5%** (420-word summaries); ministral-3-3b-2512 24.2%
- Not on the board: Llama 3.1 8B, Llama 3.2 3B, gpt-oss-20b, DeepSeek-R1 distills, SmolLM3, Qwen3.5-9B/4B, Gemma 4 E4B/12B.
- Context: the board switched to a new dataset and HHEM-2.3 in 2025–2026, so older numbers are not comparable — [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard); secondary trackers disagree on exact figures, so the GitHub README is the primary source — [CodingFleet tracker](https://codingfleet.com/blog/ai-model-hallucination-rates-2026/)

**Meeting summarization**
- "Tiny Titans" (Dialpad, NAACL 2024): "most smaller LLMs, even after fine-tuning, fail to outperform larger zero-shot LLMs in meeting summarization datasets"; FLAN-T5-Large was the exception; small models suffered on QMSum-I because transcripts exceeded a 2048-token window — [arXiv 2402.00841](https://arxiv.org/html/2402.00841v2)
- AutoMin 2025 shared task evaluates meeting-minute generation primarily with LLM-based judging plus ROUGE, on project meetings and parliamentary sessions (not QMSum/MeetingBank) — [AutoMin 2025, arXiv 2509.13814](https://arxiv.org/pdf/2509.13814v1)
- A commercial "best local LLM for summarization" ranking puts GLM-4 9B (90.1) slightly ahead of Qwen 3 8B (89.8) in the 8 GB tier, but the scoring method is unexplained — [llmconfigurator](https://llmconfigurator.com/en/best-local-llm/summarization) (low confidence)

**Grammar correction (GEC) and simplification**
- Staruch et al. (BEA 2025), adapting decoder-only LLMs for minimal-edit GEC: model size mattered and family order was "Gemma 2 > Llama 3 Small > Qwen 2.5"; best single model Gemma 2 27B reached BEA-test F0.5 78.70; CoNLL-2014 F0.5 in the high 60s — [Moonlight review of the paper](https://www.themoonlight.io/review/adapting-llms-for-minimal-edit-grammatical-error-correction) (secondary summary; originals at [BEA 2025 proceedings](https://preview.aclanthology.org/acl25-workshop-ingestion/2025.bea-1.9.pdf))
- "Evaluating Small Decoder-Only Language Models for Grammar Correction and Text Simplification" (arXiv, 7 Jan 2026): on JFLEG, GPT-3.5 Turbo ≈ 75 GLEU / 51 F0.5 vs the best SLM (Gemma 2B) ≈ 25 GLEU / 16 F0.5; on ASSET simplification Gemma 2B ≈ 55 SARI vs ≈ 59 for GPT-3.5; SLMs showed higher named-entity hallucination; authors conclude "LLMs are currently not replaceable" and "mid-sized models may offer a better balance" — [arXiv 2601.03874](https://arxiv.org/html/2601.03874v1)
- MultiGEC-2025 (Ukrainian track): fine-tuned Gemma 2 GLEU 79.55 vs one-shot Llama 3.1 baseline 68.03 — [UNLP 2026 paper](https://aclanthology.org/2026.unlp-1.13.pdf) (not English)
- "Multi-Dimensional Evaluation of LLMs for GEC" (May 2026) references Qwen2.5-7B-Instruct, Llama 3, GPT-4o, DeepSeek; body could not be read — [arXiv 2605.07635](https://arxiv.org/abs/2605.07635)

**Instruction following / ESL proxies**
- Qwen3.5-9B IFEval 91.5, MultiChallenge 54.5, MMMLU 81.2; Qwen3.5-4B IFEval 89.8 — [HF: Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Gemma 4 E4B MMMLU 76.6, 12B 83.4 — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- A 16 GB M1 side-by-side on a business explanation prompt: Gemma 4 E4B gave the richest answer but ignored the "3–4 paragraph" limit (added headings and a table); Qwen3:8b followed the 3-paragraph limit and was "clear, but simpler"; Mistral Nemo wrote 6 repetitive paragraphs — [webscraft M1 16 GB test](https://webscraft.org/blog/gemma-4-na-m1-16-gb-realni-testi-kod-tekst-shvidkist?lang=en) (anecdotal, n=1)

### Inferences
- For the project's main pain (invented to-dos, copying lines, "lost in the middle"), the Vectara data says the safest *measured* choices that fit are Gemma 3 12B and Qwen3 8B; the Qwen3.5 family's larger members regressed on faithfulness, so Qwen3.5-9B must be tested on real transcripts before trusting it for the summary step, even though its long-context scores (LongBench v2 55.2, AA-LCR 63.0) are the best in class.
- A reasonable split is: a high-IFEval model (Qwen3.5-9B or Gemma 4) for Explain and word extraction, and keep the summary prompt at temperature 0 with the "write None." rule, or use Gemma 3 12B / Qwen3 8B for the summary step if Qwen3.5-9B invents items in local tests.
- For speech coaching (grammar fixes), the GEC literature favours the Gemma family at equal size; Gemma 4 12B or E4B is the natural candidate, with the caveat that all tested GEC results are for fine-tuned models, not zero-shot prompts.
- Phi-4-mini, Ministral 3 and Llama 3.2 3B should be excluded for summarization on faithfulness grounds.

### Gaps
- No benchmark of small open models on ESL-style "explain this sentence simply" or idiom explanation was found.
- No 2025–2026 small-model evaluation on QMSum / MeetingBank / AMI with Whisper-noisy input was found.
- No zero-shot GEC numbers for Qwen3/Qwen3.5/Gemma 4/Phi-4-mini in the 4–12B range were found; the 2026 small-decoder paper only covers ≤2B models.
- Vectara does not list Qwen3.5-9B, Gemma 4 E4B/12B or Llama 3.1 8B, so the current model and the two top candidates cannot be compared there.

---

## Key question 3: Runtime on Apple Silicon (Ollama vs llama.cpp vs MLX vs LM Studio)

### Takeaway
On a 16 GB M4, Ollama still runs llama.cpp's Metal backend: its new MLX backend (0.19, March 2026) is a preview that requires 32 GB+ and silently falls back below that. Standalone `mlx-lm` works on 16 GB and is typically 20–90% faster at decode than llama.cpp, but its advantage shrinks or reverses on long prompts because prefill dominates. No source measured time-to-first-token for a 3,000-token prompt on a base M4.

### Cited Findings
- Ollama 0.19 (31 March 2026) switched the Mac backend to MLX; Ollama's own numbers on Qwen3.5-35B-A3B int4, M4 Max 32-core: prefill 1,154 → 1,810 tok/s (+57%), decode 57.8 → 112 tok/s (+93%); the feature is off by default (`OLLAMA_USE_MLX=1`), only one model was accelerated in 0.19, Gemma 4 MLX support arrived in 0.20, and the minimum is 32 GB unified memory ("Below that, Ollama falls back to llama.cpp Metal silently"); "standalone mlx-lm can run 7B–14B models on 16GB machines" — [runaihome: Ollama MLX 2026](https://runaihome.com/blog/ollama-mlx-apple-silicon-2026/); same numbers relayed by [Level Up Coding](https://levelup.gitconnected.com/ollama-mlx-nearly-doubles-llm-speed-on-your-mac-58-to-112-tok-s-and-your-old-models-get-none-of-fd1a9ec531fb)
- Peer-reviewed-style comparison (Oct 2025, Mac Studio M2 Ultra 192 GB, Qwen-2.5 models): MLX ≈ 230 tok/s, MLC-LLM ≈ 190, llama.cpp ≈ 150 (short context); MLX "achieving highest throughput" — [arXiv 2511.05502](https://arxiv.org/pdf/2511.05502)
- Third-party M4 Max 128 GB: Ollama (pre-MLX) 48 tok/s, raw llama.cpp 72, mlx-lm 131.8; Qwen3-0.6B 4-bit 525.5 (MLX) vs 281.5 (llama.cpp) — relayed in [Level Up Coding](https://levelup.gitconnected.com/ollama-mlx-nearly-doubles-llm-speed-on-your-mac-58-to-112-tok-s-and-your-old-models-get-none-of-fd1a9ec531fb)
- Long prompts reverse the picture: MLX benchmarks "often report decode-phase throughput only"; at ~8.5K tokens on an M1 Max MLX's effective throughput including prefill fell to ~3 tok/s despite 51 tok/s decode; with a 650-token prompt llama.cpp was 20 tok/s effective vs 13 for MLX — [openclawdc: MLX vs llama.cpp](https://openclawdc.com/blog/mlx-vs-llama-cpp-apple-silicon/); a separate write-up titled "MLX runs local LLMs 3× faster than llama.cpp — until your context hits 40k" — [Towards AI](https://pub.towardsai.net/apples-mlx-runs-local-llms-3x-faster-than-llama-cpp-until-your-context-hits-40k-715ec441afbb)
- Community rule of thumb: Macs have slow prefill, "roughly 250 tokens/s" so a 64K prompt takes ~3 minutes before generation — [Level1Techs thread](https://forum.level1techs.com/t/gemma-4-12b-on-16gb-hardware-any-testers-here/251039?page=2) (anecdotal, chip unspecified)
- Apple reports a 4.06× TTFT improvement for Qwen 14B 4-bit on M5 vs M4 (prefill is the M4's weak spot) — relayed by [digitalapplied MLX 2026 guide](https://www.digitalapplied.com/blog/apple-mlx-framework-local-ai-developers-2026-guide)
- Measured on **Mac Mini M4 16 GB** with gpt-oss-20b: 7.34 s TTFT, 17.84 tok/s decode — [Micro Center](https://www.microcenter.com/site/mc-news/article/can-your-pc-run-gpt-oss-ai.aspx)
- Community range for 8–9B Q4 on 16 GB Macs: 20–40 tok/s (InsiderLLM, "numbers come from community reports"; the site benchmarks on an RTX 3090, not Macs) — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/); one guide computes a bandwidth ceiling of ~24 tok/s for a 4.9 GB model on a 120 GB/s base M4 — [like2byte](https://like2byte.com/mac-mini-m4-16gb-local-llm-benchmarks-roi/)
- Local measurement on this project's Mac: llama3.1:8b via Ollama ≈ 21 tok/s decode, ~4 s cold load — project CLAUDE.md decision #14
- Wall-clock on a 16 GB M1 (Ollama 0.20.5), text task: Gemma 4 E4B ~1.5 min (37 s thinking + ~1 min writing) vs Qwen3:8b ~38 s (18 s thinking + 20 s writing) vs Mistral Nemo ~30 s — [webscraft M1 16 GB test](https://webscraft.org/blog/gemma-4-na-m1-16-gb-realni-testi-kod-tekst-shvidkist?lang=en)
- KV-cache quantization: in Ollama set `OLLAMA_KV_CACHE_TYPE=q8_0` (needs flash attention); q8_0 roughly halves KV memory with negligible quality loss, q4_0 quarters it with more loss at long context — [smcleod: K/V quantisation in Ollama (Dec 2024)](https://smcleod.net/2024/12/bringing-k/v-context-quantisation-to-ollama/); [llmhardware.io guide](https://llmhardware.io/guides/kv-cache-quantization-ollama-llama-cpp); Metal flash attention is a hard prerequisite — [Hannecke: tuning llama.cpp on Apple Silicon](https://medium.com/@michael.hannecke/tuning-llama-cpp-on-apple-silicon-843f37a6c3dc); a llama.cpp issue reports mixed q8_0/q4_0 K/V settings failing on Metal — [ggml-org/llama.cpp #21450](https://github.com/ggml-org/llama.cpp/issues/21450)

### Inferences
- For this project (16 GB), moving to `mlx-lm` would give a decode speedup of maybe 1.2–1.9× on Explain streaming, but the Summary step (3,000–8,000-token prompts) is prefill-bound where MLX is not reliably faster on M-series. Given "fewer dependencies" and Ollama's JSON-schema `format`, keep Ollama for now and re-check when Ollama's MLX backend drops the 32 GB floor.
- Estimated TTFT for a 3,000-token Explain-more / chunk prompt on a base M4 with an 8–9B Q4 model: ~6–15 s at 200–500 tok/s prefill (inference from the community prefill figure and the Micro Center 7.3 s TTFT for a 20B MoE; not measured).
- Turn on `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` to make a 12B model plus an 8K context fit comfortably.

### Gaps
- No measured prompt-processing tok/s or 3,000-token TTFT for an 8B Q4 model on a base M4 16 GB was found in any source (all were M4 Pro/Max, M1, or estimators).
- No LM Studio-specific numbers for base M4 were found; it uses the same llama.cpp/MLX engines.
- Whether Ollama's MLX backend now supports 16 GB machines after 0.20 could not be confirmed.

---

## Key question 4: Memory budgeting on 16 GB with Whisper + speaker model + LLM resident

### Takeaway
macOS lets the GPU wire roughly 70–75% of unified memory by default (≈11–12 GB on 16 GB); `sudo sysctl iogpu.wired_limit_mb=12288..13312` raises it but leaves macOS 3–4 GB. With ~1.2 GB for Whisper + speaker embedding and ~1–2 GB for Postgres/FastAPI/macOS churn, the LLM (weights + KV + runtime) should stay at or under ~8 GB: a 9B dense model at Q4 (~6.6 GB) with an 8–16K context is comfortable, a 12B at Q4 (~6.7–7.5 GB) is the ceiling, and anything that needs ≥13 GB (gpt-oss-20b, any 25–35B MoE) is out.

### Cited Findings
- Default Metal wired limit is "roughly 11GB" on 16 GB, since macOS wires only about 70% to the GPU; common overrides are 12288 MB or 13312 MB via `sudo sysctl iogpu.wired_limit_mb=…`; the change is lost on reboot; leave macOS "at least 3–4GB" or the machine pages; "once memory is wired to the GPU, macOS can't take it back" — [devnote: override macOS Metal VRAM cap](https://github.com/ivanopcode/devnote-override-macos-metal-vram-cap); [InsiderLLM Ollama Mac setup](https://insiderllm.com/guides/ollama-mac-setup-optimization/)
- MLX exposes the same knob programmatically (`mlx.core.set_wired_limit`) — [MLX docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html)
- Rule of thumb for 16 GB Macs: ~12–13 GB usable for model + context; model file ≤ 60–70% of total memory (≈10 GB); macOS itself needs 2–3 GB — [InsiderLLM Mac guide](https://insiderllm.com/guides/best-local-llms-mac-2026/)
- gpt-oss-20b on a 16 GB Mac mini M4 consumed 13.05 GB RAM (GGUF) and the MLX build swapped ~1 GB and failed — [mlx-lm issue #644](https://github.com/ml-explore/mlx-lm/issues/644)
- Qwen3.5-35B-A3B at Q4 is ~20 GB and needs ≥32 GB; "24GB Macs fall below the floor" — [runaihome](https://runaihome.com/blog/ollama-mlx-apple-silicon-2026/)
- A 16 GB user fixed Gemma 4 out-of-memory errors by "dropping to E4B and closing other apps" — [search summary of a Reddit snapshot](https://reddit.sentinel-team.org/posts/1sgleat/snapshots/2026-04-09T16%3A11%3A00.655487Z) (anecdotal)
- Gemma 4 12B at 131K context with q8_0 KV consumed nearly all of a 16 GB GPU (1.5 GB free) — [Level1Techs thread](https://forum.level1techs.com/t/gemma-4-12b-on-16gb-hardware-any-testers-here/251039?page=2)

### Inferences
- Budget (estimates): macOS + Postgres + FastAPI ≈ 3.5–4.5 GB; faster-whisper small.en int8 + CTranslate2 runtime ≈ 0.6–1 GB; speaker-embedding model ≈ 0.1–0.3 GB; leaves ≈ 10 GB; keep the LLM (weights + KV + Metal buffers) ≤ ~8 GB to avoid paging during long meetings. That admits Qwen3.5-9B Q4_K_M (6.6 GB) or Gemma 4 12B Q4 (~6.7–7.5 GB) with contexts up to ~8–16K and q8_0 KV; Qwen3 14B Q4 (9 GB) is too tight.
- Because the summary job runs after Stop (Whisper idle), the project could in principle unload Whisper and allow a larger summary model, but the simplest design is one LLM under 8 GB for everything.

### Gaps
- No source gave measured Metal memory for Qwen3.5-9B or Gemma 4 12B with a specific context size on Apple Silicon.
- Apple does not document how the automatic wired limit is calculated; the 70–75% figure is community-derived.

---

## Key question 5: Structured output (JSON for word extraction) and strict formats

### Takeaway
Prompt-only JSON from sub-5B models is unreliable (a 2025 test saw Gemma-3-4B, Qwen3-4B and Phi-4-mini all fail a strict JSON prompt), so the project should keep using Ollama's grammar-constrained `format` (JSON schema) plus code-side validation, which it already does. Among models that fit 16 GB, Qwen3.5-9B has the best measured structured/function-calling score (BFCL-V4 66.1) and anecdotal reports favour Gemma 4 E4B and Qwen3.5-9B.

### Cited Findings
- BastionRank (2025, on-device models): Gemma-3-4B-Instruct, Qwen3-4B and Phi-4-mini-instruct "all failed the JSON prompt but passed a key-value prompt"; strict JSON from a general local model is "not a reliable strategy without specialized fine-tuning" — [BastionRank results](https://bastionai.github.io/blog/bastionrank-benchmark-results)
- Grammar-constrained generation is the most reliable approach; a recommended edge setup is Qwen3-4B-Instruct-2507 Q4_K_M via llama.cpp + GBNF; the May 2026 guide's picks for structured output are Qwen 3.6-27B / 35B-A3B and Gemma 4 26B-A4B (all too large for 16 GB) — [InsiderLLM structured output guide (May 2026)](https://insiderllm.com/guides/structured-output-local-llms/)
- Reliable JSON "requires schema-aware constrained decoding plus semantic validation; prompting alone cannot guarantee parseable or correct fields" — [ZimaSpace](https://shop.zimaspace.com/en-ca/blogs/tech-ai-hub/features-reliable-json-output-local-llm)
- Anecdotal: "Gemma4:e4b is the most reliable for structured output among the local models they tried, with Qwen3.5:9B close behind"; the same poster says structured output is unreliable below 7B — [Reddit snapshot via search](https://reddit.sentinel-team.org/posts/1szsdyb/snapshots/2026-05-02T03%3A06%3A21.60641Z) (one user, unverified)
- Qwen3.5-9B BFCL-V4 66.1, Qwen3.5-4B 50.3, Qwen3-30B-A3B-Thinking 42.4; TAU2-Bench 79.1 / 79.9 — [HF: Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- Gemma 4 Tau2 (avg of 3): 12B 69.0, E4B 42.2 — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- Phi-4-mini is positioned as "sufficient for routing, intent, and structured-output work when the task is narrow" — [vdf.ai](https://vdf.ai/blog/best-small-language-models/)

### Inferences
- The project's existing design (Ollama `"format": "json"` at temperature 0, retry once, validate phrases in code) is the right pattern; upgrading `format` from the generic `"json"` to an explicit JSON schema (Ollama supports schema-constrained output) would remove the remaining shape failures regardless of model.
- Function-calling scores (BFCL, Tau2) are the closest public proxy for "follows a strict output format"; by that proxy Qwen3.5-9B > Gemma 4 12B > Qwen3.5-4B > Gemma 4 E4B.

### Gaps
- No rigorous head-to-head JSON-reliability benchmark covering Qwen3.5-9B, Gemma 4 E4B/12B, Qwen3-8B and Phi-4-mini was found; a "sub-4B test of eight GGUF models with JSON-schema response formats" was referenced by title only.

---

## Ranked shortlist for this Mac and these four jobs

### Takeaway
Replace `llama3.1:8b` with **Qwen3.5-9B (Q4_K_M, thinking off for Explain)** as the first candidate, validate its summary faithfulness on 2–3 real meeting transcripts against **Qwen3-8B** (the safest measured summarizer that fits), and keep **Gemma 4 E4B** as the fast/light alternative and **Gemma 4 12B** as the quality-ceiling option if speed is acceptable. Do not adopt gpt-oss-20b, Phi-4-mini, Ministral 3, or any 25–35B MoE on this hardware.

### Cited Findings (ranking rationale, all numbers cited above)
1. **Qwen3.5-9B** — Apache 2.0; ~6.6 GB Q4_K_M; 262K context; IFEval 91.5 (best in class), LongBench v2 55.2 and AA-LCR 63.0 (best long-context scores of any candidate, directly relevant to "lost in the middle"), MMMLU 81.2, BFCL-V4 66.1; 20–40 tok/s community range on 16 GB Macs. Risks: thinking on by default (must disable for Explain); no Vectara row, and Qwen3.5-27B/35B-A3B scored 12.1%/10.5% hallucination vs 5.9% for Qwen3-32B — [HF Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B); [Vectara](https://github.com/vectara/hallucination-leaderboard); [InsiderLLM](https://insiderllm.com/guides/best-local-llms-mac-2026/)
2. **Gemma 4 E4B** — Apache 2.0; 8B total / 4.5B effective; ~4.5 GB Q4_K_M; 128K context; MMLU-Pro 69.4; fastest of the quality options (25–40 tok/s range); audio-capable; anecdotally strongest for structured output; weak long-context (MRCR 25.4%) and one n=1 test showed it ignoring a length limit — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); [webscraft M1 test](https://webscraft.org/blog/gemma-4-na-m1-16-gb-realni-testi-kod-tekst-shvidkist?lang=en)
3. **Gemma 4 12B** — Apache 2.0; 11.95B; 256K context; MMLU-Pro 77.2, MMMLU 83.4, MRCR 43.4%; QAT GGUF ~6.7 GB (community claim); expected ~10–15 tok/s on a base M4 (inference from bandwidth; estimators say single digits at aggressive quant); GEC literature favours the Gemma family — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); [Level1Techs](https://forum.level1techs.com/t/gemma-4-12b-on-16gb-hardware-any-testers-here/251039?page=2)
4. **Qwen3-8B** — Apache 2.0; ~5.2 GB; best *measured* faithfulness that fits (Vectara 4.8%, 99.9% answer rate, short 84-word summaries); a proven, well-supported Ollama model; weaker long-context and older generation — [Vectara](https://github.com/vectara/hallucination-leaderboard)
5. **Gemma 3 12B** — Vectara 4.4% (best small open model on the board); but Gemma 3 license (not Apache), ~7–8 GB at Q4, slower, and superseded by Gemma 4 12B on every capability benchmark (MMLU-Pro 67.6 for Gemma 3 27B vs 77.2 for Gemma 4 12B) — [Vectara](https://github.com/vectara/hallucination-leaderboard); [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- **Excluded:** gpt-oss-20b (13 GB resident, 7.3 s TTFT, 17.8 tok/s on this exact machine class, no room for Whisper) — [Micro Center](https://www.microcenter.com/site/mc-news/article/can-your-pc-run-gpt-oss-ai.aspx), [mlx-lm #644](https://github.com/ml-explore/mlx-lm/issues/644); Phi-4-mini (23.5% hallucination) and Ministral 3 (19–24%) — [Vectara](https://github.com/vectara/hallucination-leaderboard); Qwen3-30B-A3B / Qwen3.5-35B-A3B / Gemma 4 26B-A4B / Nemotron-3-Nano-30B-A3B / Qwen3.6-27B (15–20 GB at Q4) — [runaihome](https://runaihome.com/blog/ollama-mlx-apple-silicon-2026/), [InsiderLLM](https://insiderllm.com/guides/best-local-llms-mac-2026/); DeepSeek-R1 distills (reasoning traces add latency, no faithfulness data); Llama 3.2 3B (no quality edge over the above).

### Inferences
- Per-job mapping: Explain (streaming, <1 s first token) → Qwen3.5-9B with thinking off, or Gemma 4 E4B if the 9B's decode speed on this M4 is under ~20 tok/s. Summary (temperature 0, chunked) → whichever of Qwen3.5-9B / Qwen3-8B / Gemma 4 12B invents the fewest items in a local test; Vectara data makes Qwen3-8B the conservative default. Word extraction → Qwen3.5-9B with JSON-schema `format`. Speech coaching (grammar, fillers, interview feedback) → Gemma 4 12B or E4B, given the GEC evidence for the Gemma family and the 12B's higher MMLU-Pro; thinking can be enabled for this offline-tolerant job.
- Runtime: stay on Ollama (llama.cpp Metal on 16 GB), enable flash attention and q8_0 KV cache, keep `OLLAMA_KEEP_ALIVE` warm-up as today; revisit `mlx-lm` only for the Explain path if measured decode is the bottleneck.
- Because none of the three strongest candidates is on a faithfulness leaderboard, the decisive step is a local A/B on this project's own saved sessions (same chunks, temperature 0), scoring invented to-dos and copied lines by hand.

### Gaps
- No single source measured all of decode tok/s, prefill tok/s and peak memory for Qwen3.5-9B, Gemma 4 E4B and Gemma 4 12B on a base M4 16 GB; these must be measured locally (`ollama run … --verbose`, `ollama ps`, Activity Monitor memory pressure).
- Faithfulness of Qwen3.5-9B, Gemma 4 E4B and Gemma 4 12B on summarization is unmeasured publicly.
