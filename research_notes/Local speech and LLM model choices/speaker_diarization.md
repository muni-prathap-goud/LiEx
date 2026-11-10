# Local "who is speaking" (speaker diarization) options for live meetings on a Mac Mini M4 16 GB (as of 2026-11-09)

Context for the writer: the current setup is sherpa-onnx speaker embeddings (NVIDIA titanet_small ONNX, cosine threshold 0.4) computed per sentence, live, plus a two-pass re-label after the meeting. Known problems: far-field/quiet audio splits one person into several, utterances under 1 s get mislabeled, a person who changes their voice gets split, and the label should appear in under 1 s while the person is still talking.

All DER numbers below depend heavily on scoring protocol (collar, whether overlap is scored). Where a source states the protocol, it is given. Numbers from different sources are not directly comparable.

---

## Key question 1: State of the art for offline diarization that can run on a Mac (pyannote, Sortformer/Nemotron, sherpa-onnx, DiariZen, WhisperX, embedding models) and their DER numbers

### Takeaway
As of late 2026 the strongest open, commercially usable, Mac-runnable diarizer is NVIDIA's **Nemotron-3-Diarization** (Sept 2026, ~100M params, 8 speakers, OpenMDW license, streaming + offline, AMI-SDM 11.1% DER at 0 s collar) which roughly halves the error of the pyannote 3.1 / community-1 clustering pipelines on meeting data and runs on an M4 16 GB Mac through PyTorch MPS at ~260x real time. Pure embedding-plus-clustering pipelines (what sherpa-onnx and the current titanet_small setup do) are the weakest class on meetings, with pyannote 3.1 at ~22% and sherpa/3D-Speaker-style pipelines at ~26% DER on AMI.

### Cited Findings

**pyannote (3.1, community-1, precision-2)**
- pyannote `speaker-diarization-community-1` is released under CC-BY-4.0, is gated (you must accept conditions and use a Hugging Face token to download; after download it runs fully offline). Components: powerset segmentation model, WeSpeaker speaker embedding, VBx (Bayesian HMM) clustering. It also returns an `exclusive_speaker_diarization` output (backported from precision-2) to simplify aligning speaker turns with transcript timestamps. — [pyannote/speaker-diarization-community-1 model card](https://huggingface.co/pyannote/speaker-diarization-community-1)
- pyannote's own DER table (fully automatic, **no collar, overlap scored**, updated Sept 2025): AMI (SDM, single distant mic) 3.1 = 22.7, community-1 = 19.9, precision-2 = 15.6; AMI (IHM) 18.8 / 17.0 / 12.9; AISHELL-4 12.2 / 11.7 / 11.4; DIHARD 3 full 21.4 / 20.2 / 14.7; VoxConverse v0.3 11.2 / 11.2 / 8.5; AliMeeting ch1 24.5 / 20.3 / 15.2; CALLHOME part 2 28.5 / 26.7 / 16.6. Precision-2 is a commercial cloud/on-prem model, not open. — [pyannote/speaker-diarization-community-1 model card](https://huggingface.co/pyannote/speaker-diarization-community-1)
- Speed on an NVIDIA H100: 37 s per hour of audio for 3.1 vs 14 s per hour for community-1 (DIHARD 3); the pyannote.audio 4.0 codebase is MIT, the pipeline weights CC-BY-4.0. — [pyannote-audio 4.0.0 on PyPI](https://pypi.org/project/pyannote-audio/4.0.0/); [pyannoteAI community-1 blog](https://pyannote.ai/blog/community-1)
- pyannote says community-1 brings "significant improvement in terms of speaker counting and assignment" over 3.1, and that STT models "often struggle with overlapped speech and short backchannels". — [pyannoteAI community-1 blog](https://pyannote.ai/blog/community-1)
- Independent (ETH Zürich, Sept 2025) out-of-the-box benchmark, 196.6 h over CALLHOME, VoxConverse, AMI, AliMeeting: pyannote 3.1 English DER 11.5%, PyannoteAI (precision-2 API) 6.6%, DiariZen 7.0%, Sortformer v2-streaming 14.1%. By speaker count, pyannote 3.1 was 19.9% at 2 speakers and 17.1% at 4; Sortformer v2-stream 10.4% at 2 and 13.2% at 4 but 22.7% at 5+ (4-speaker cap). Missed speech was the dominant error; segments under 0.5 s accounted for under 5% of errors, so the main problem is boundary precision, not short-segment detection. Speed (RTFx, GPU): Sortformer v2 214x, pyannote 3.1 45x, DiariZen 20x. — [Benchmarking Diarization Models, arXiv 2509.26177](https://arxiv.org/html/2509.26177v1)
- Independent (Soniqo, Apple Silicon, 132 recordings in 8 languages, automatic speaker count): on real English conversation pyannote community-1 15.22% DER vs Sortformer streaming 13.81% vs Sortformer offline 14.34%; on German community-1 was 20.22% vs Sortformer 8.38%. Nemotron 3 (MLX export) 10.31% English, 10.98% overall; speaker-count exact agreement 85.6%. — [Soniqo diarization benchmark](https://soniqo.audio/benchmarks/diarization)

**NVIDIA Sortformer / Nemotron-3-Diarization**
- `diar_streaming_sortformer_4spk-v2.1`: 117M params, NVIDIA Open Model License, max 4 speakers (degrades at 5+), 16 kHz mono, 80 ms output frames. DER at 0 s collar, overlap scored: AMI SDM 17.80 (30.4 s latency) / 20.57 (1.04 s latency); AMI IHM 15.90 / 16.67; AliMeeting far 13.55 / 15.60; AliMeeting near 11.73 / 12.60; DIHARD III full 19.49 / 20.21; CALLHOME full (0.25 s collar) 10.10 / 11.19. Primarily English training data. — [nvidia/diar_streaming_sortformer_4spk-v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)
- `nvidia/nemotron-3-diarization` (released 2026-09-23): ~100M params (99.2M), OpenMDW License v1.1 ("ready for commercial or non-commercial use"), 8 speaker slots ordered by first arrival, streaming and offline, no max duration with chunked inference. DER (0 s collar except CALLHOME 0.25 s), at 30.4 s / 1.04 s / 0.64 s / 0.32 s latency: AMI SDM 11.14 / 12.80 / 13.06 / 12.95 (baseline Sortformer v2.1: 21.42 / 21.73 / 23.89); AMI MHM 9.25 / 9.48 / 9.62 / 10.05; AliMeeting Far 10.47 / 10.80 / 11.03 / 11.60; DIHARD III 12.73 / 13.18 / 13.28 / 13.55; NOTSOFAR1 single-channel 11.00 / 12.77 / 13.35 / 14.53 (baseline 30.49). Speaker-count accuracy on DIHARD III: 81.47% vs 75.29% for Sortformer v2.1. Training/eval languages include English, Mandarin, Hindi, Kannada, Telugu, Bengali. Listed runtime is NeMo v3.0 / PyTorch; GPU list is NVIDIA only, "preferred OS Linux". — [nvidia/nemotron-3-diarization](https://huggingface.co/nvidia/nemotron-3-diarization)
- Nemotron-3-Diarization was run on a **Mac with Apple M4, 16 GB RAM, macOS 26.7** via Hugging Face Transformers on the MPS backend (not NeMo): ~27 min (1,615 s) of meeting audio diarized in 6.16 s (RTF 262x), model load under 1 s, 7 speakers found without pre-setting the count, backchannels and overlapping speech judged "quite clean" by the author (no ground truth measured). Needed Transformers from GitHub main at the time (Oct 2026). Memory not reported. — [DevelopersIO, 2026-10-02](https://dev.classmethod.jp/articles/nemotron-3-diarization-local-mac/)
- Kili (Aug 2026) summary of licenses: Sortformer v1 CC-BY-NC-4.0 (non-commercial); Streaming Sortformer v2 CC-BY-4.0; DiariZen code MIT but weights CC-BY-NC-4.0 (research only, because RAMC/MSDWild/DIHARD-3 training corpora forbid commercial use); WhisperX "inherits the licence of whichever diarization model it calls" and has no native diarizer. — [Kili Technology diarization guide, 2026-08-07](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026)

**DiariZen (BUT, WavLM-based)**
- Code MIT, weights CC BY-NC 4.0 (research only). DER no collar: AMI-SDM 13.9 (pyannote 3.1 22.4), AliMeeting far 10.8 (24.4), DIHARD3 14.5 (21.7), VoxConverse 9.1 (11.3), AISHELL-4 10.1 (12.2), NOTSOFAR-1 16.7. Offline only; install targets CUDA 12.1. — [BUTSpeechFIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen)

**sherpa-onnx**
- sherpa-onnx offline diarization = a segmentation model (`sherpa-onnx-pyannote-segmentation-3-0`, or `sherpa-onnx-reverb-diarization-v1`) + a speaker embedding model (3D-Speaker or NeMo, fp32 and int8) + clustering. The docs page gives no DER or speed numbers. — [sherpa-onnx speaker diarization docs](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)
- sherpa-onnx speaker-embedding ONNX assets (all fp32, no int8 on the release page): 3D-Speaker `campplus_sv_en_voxceleb_16k` 28.2 MB, `eres2net_sv_en_voxceleb_16k` 25.3 MB, `eres2netv2_sv_zh-cn_16k-common` 68.1 MB, `eres2net_large_sv_zh-cn_3dspeaker` 111 MB; WeSpeaker `en_voxceleb_CAM++` and `CAM++_LM` 27.9 MB, `resnet34` / `resnet34_LM` 25.3 MB, `resnet152_LM` 75.5 MB, `resnet221_LM` 90.6 MB, `resnet293_LM` 109 MB; NeMo `titanet_small` 38.4 MB, `titanet_large` 96.7 MB, `speakernet` 22.3 MB. — [sherpa-onnx speaker-recognition-models release assets](https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/speaker-recongition-models)
- Senko (a modified 3D-Speaker pipeline: pyannote segmentation-3.0 or Silero VAD → CAM++ embeddings → spectral or UMAP+HDBSCAN clustering; CoreML on Mac; MIT) reports its best DER as 13.5% VoxConverse, 13.3% AISHELL-4, **26.5% AMI-IHM**, and 7.7 s per hour of audio on an Apple M3. This is the same class of pipeline as the sherpa-onnx one. — [narcotic-sh/senko](https://github.com/narcotic-sh/senko)
- FluidAudio's offline VBx pipeline (pyannote community-1 models on CoreML): VoxConverse (232 clips) 15.1% DER / 122x RTFx at default settings (step ratio 0.2, min duration 1.0 s), 13.9% DER / 65x at max accuracy; pyannote community-1 in PyTorch is quoted as 1.5–2x RTFx on CPU and 20–25x on MPS versus 65–122x on the Neural Engine. Default benchmark hardware is an M4 Pro 48 GB. — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks)

**Speaker embedding models (verification EER, full-length VoxCeleb1-O unless noted)**
- WeSpeaker ResNet293 0.447% EER VoxCeleb1-O; WeSpeaker VoxSRC2023 baselines: CAM++ 0.654%, ECAPA-TDNN 0.728%. — [WeSpeaker VoxSRC2023 baselines, arXiv 2306.15161](https://arxiv.org/pdf/2306.15161)
- Kiwano (2026) cross-toolkit comparison: 3D-Speaker ERes2Net-large-lm 0.52% Vox1-O / 1.44% Vox1-H; WeSpeaker ResNet-293 0.53% / 1.31%. — [Kiwano, arXiv 2606.22369](https://arxiv.org/pdf/2606.22369)
- CAM++ has 51% fewer parameters and 18% lower EER than ECAPA-TDNN on VoxCeleb1-O. — [CAM++, arXiv 2303.00332](https://arxiv.org/pdf/2303.00332)
- ERes2NetV2 (17.8M params): 0.61% Vox1-O, 0.76% Vox1-E, 1.45% Vox1-H; ECAPA-TDNN (20.8M) 0.82% Vox1-O; ERes2Net (6.6M) 0.83%. — [ERes2NetV2, arXiv 2406.02167](https://arxiv.org/html/2406.02167v1)
- TitaNet paper: TitaNet-S 6.4M, TitaNet-M 13.4M, TitaNet-L 25.3M params; abstract says TitaNet-S "achieves near state-of-the-art diarization results". — [TitaNet, arXiv 2110.04410](https://arxiv.org/abs/2110.04410v1)
- NVIDIA `titanet_large` model card: ~23M params, 0.66% EER on VoxCeleb1 clean trial list. — [nvidia/speakerverification_en_titanet_large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)
- NVIDIA `titanet_small` NGC card: 192-dim embeddings; trained on VoxCeleb1+2 dev, Fisher, Switchboard, LibriSpeech with RIR noise; the card's performance section lists a model with 6.4M params and **1.08% EER** on VoxCeleb1 clean (the page labels it "TitaNet-L" but 6.4M is the paper's TitaNet-S size, so this is most likely the small model's number). — [NGC titanet_small](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small)

### Inferences
- The current titanet_small setup sits at the bottom of the accuracy ladder: 1.08% EER (vs 0.45–0.66% for ResNet293/ERes2NetV2/titanet_large), and per-sentence embedding + threshold is a cruder version of the 3D-Speaker / pyannote-3.1 clustering class that scores 22–26% DER on AMI. Switching to a stronger embedding (WeSpeaker ResNet34-LM, CAM++, or ERes2NetV2 in sherpa-onnx) is a drop-in gain but will not close the gap to end-to-end models.
- The ~2x reduction in AMI-SDM DER from Nemotron-3-Diarization over Sortformer v2.1 and pyannote community-1, combined with the verified run on exactly the owner's hardware (M4, 16 GB, MPS), makes it the single most promising upgrade. It is end-to-end (no embedding threshold to tune), handles overlap and backchannels, and counts speakers itself.
- Soniqo's independent numbers (community-1 15–23% DER on real conversations, 35–45% on their synthetic set) suggest the pyannote clustering pipeline is fragile out of domain, which matches the owner's "one person split into several" symptom.

### Gaps
- No source gave a DER for the exact sherpa-onnx pipeline (pyannote segmentation 3.0 + 3D-Speaker/NeMo embedding + its clustering); Senko's 26.5% AMI-IHM is the closest proxy.
- No published EER for titanet_small on a labeled trial list other than the ambiguous NGC card entry (1.08%).
- No peak-memory figure for Nemotron-3-Diarization or Sortformer on Apple Silicon was found.
- "diarizers" (Hugging Face library) was not found in any 2025–2026 source; not covered.

---

## Key question 2: Streaming / online diarization — which systems label speakers in real time with low latency, and at what latency and accuracy

### Takeaway
End-to-end streaming models (Nemotron-3-Diarization at 0.32–1.04 s input-buffer latency, Streaming Sortformer v2.1 at 1.04 s, LS-EEND at ~1 s) now give DER within 1–3 points of their own offline mode, which is far better than the clustering-style streaming (diart, FluidAudio chunked pyannote) that loses 10–15 DER points. The sub-1-second label target is achievable with Nemotron-3 (0.32 s or 0.64 s configs) at ~13% AMI-SDM DER.

### Cited Findings
- Nemotron-3-Diarization latency configurations (input-buffer latency, 80 ms frames): offline 30.4 s; low 1.04 s; very low 0.64 s; ultra-low 0.32 s (paper abstract says a single checkpoint can go to 80 ms; card recommends 0.32 s as the floor). AMI SDM DER at 0.32 s = 12.95%, 0.64 s = 13.06%, vs 11.14% offline. RTFx at batch 1, 0.32 s config: 12.5x eager / 54x compiled on an RTX PRO 5000. — [nvidia/nemotron-3-diarization](https://huggingface.co/nvidia/nemotron-3-diarization)
- Streaming Sortformer v2.1: "low latency" config CHUNK 6 + RIGHT_CONTEXT 7 frames = 1.04 s, RTF 0.093 on an RTX 6000 Ada; "very high latency" 30.4 s, RTF 0.002. Latency is input-buffer only (excludes compute). AMI SDM 20.57% at 1.04 s vs 17.80% at 30.4 s. — [nvidia/diar_streaming_sortformer_4spk-v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)
- Sortformer v2.1 CoreML port for Apple Silicon (CC-BY-4.0): default/low-latency variant ~1.04 s (metrics table says ~1.12 s), ~5.7x RTFx on an M4 Max; the 30.4 s "NVIDIA High" variant ~125x RTFx. Static shapes (112-frame chunks); Swift via FluidAudio plus `streaming_inference.py` / `mic_inference.py` Python scripts; no accuracy or memory numbers. — [aoiandroid/diar-streaming-sortformer-coreml README](https://huggingface.co/aoiandroid/diar-streaming-sortformer-coreml/blob/main/README.md)
- FluidAudio ran Sortformer (30.4 s offline config) on an Apple M2 (2022, macOS 26.1) on AMI SDM: average DER 31.7% (miss 21.5, FA 0.5, confusion 9.7), RTFx ~127x. — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks)
- LS-EEND (Westlake Univ., TASLP, revised Sept 2025): frame-wise streaming with online attractors, up to 8 flexible speakers, 1-hour recordings; latency ~1.07 s (reported as 1 s); DER CALLHOME 12.11%, DIHARD II 27.58%, DIHARD III 19.61%, AMI eval 20.76%; RTF 0.028 on CPU vs 0.247 for online EEND-EDA on the same CPU. Architecture: 4 encoder blocks, 2 decoder blocks, 256 hidden. — [LS-EEND, arXiv 2410.06670](https://arxiv.org/html/2410.06670v2)
- LS-EEND CoreML port (MIT): 10 Hz output frames (one every 100 ms); AMI variant 4 configured / 6 output speaker slots, DIHARD variants up to 10/12; stateful step models needing a custom driver loop; 8 kHz front end; outputs need speaker-slot alignment post-processing. — [FluidInference/ls-eend-coreml README](https://huggingface.co/FluidInference/ls-eend-coreml/blob/main/README.md)
- FluidAudio recommends LS-EEND as its streaming diarizer (100 ms frame updates, 900 ms tentative preview, up to 10 speakers), Sortformer as the alternative ("stronger speaker identity stability but a 4-speaker cap"), and pyannote 3.1 online as legacy ("slower, usually needs chunks of at least 5 seconds"). — [FluidInference/FluidAudio](https://github.com/FluidInference/FluidAudio)
- FluidAudio's chunked-pyannote streaming pipeline on AMI SDM: 5 s chunk / threshold 0.8 → 26.2% DER; 10 s chunk → 33.3%; 3 s chunk + 1 s overlap → 49.7%; the page warns streaming DER is "10–15% worse than offline". — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks)
- diart (MIT; Université Paris-Saclay/CNRS): rolling buffer, default `step = latency = 0.5 s`, adjustable 0.5–5 s; default models `pyannote/segmentation` + `pyannote/embedding` (gated, HF token needed); also supports WeSpeaker ResNet34 ONNX, SpeechBrain ECAPA, TitaNet-L. Tuned hyper-parameters (tau_active / rho_update / delta_new): AMI 0.507 / 0.006 / 1.057, DIHARD III 0.555 / 0.422 / 1.517. No MPS support mentioned. — [juanmc2005/diart](https://github.com/juanmc2005/diart); [diart on PyPI](https://pypi.org/project/diart/0.1)
- A 2024 latency study (Aperdannier et al.) measured diart with pyannote segmentation+embedding at ~0.057 s mean compute latency per step and FS-EEND at ~0.058 s on the same hardware (compute only, excludes the buffer latency). — summarised at [themoonlight.io review of arXiv 2407.04293](https://www.themoonlight.io/review/systematic-evaluation-of-online-speaker-diarization-systems-regarding-their-latency) (secondary source)
- In diart, the embedding model accounts for most of the end-to-end latency; pruning does not improve it. — [arXiv 2408.02341](https://arxiv.org/html/2408.02341v1)
- A 2024 review notes DER falls as accepted latency rises but levels off at a system-specific point: around 3 s for Coria et al. (diart) and a 15 s window for Morrone et al. — [arXiv 2406.14464](https://arxiv.org/pdf/2406.14464)
- pyannoteAI's commercial **Live-1** (launched July 2026, cloud WebSocket API): ~100 ms chunks, sub-300 ms end-to-end latency, up to 8 speakers; the post says diart's sliding-window design "was expensive because it recomputed a lot". Not open. — [pyannoteAI Live-1 blog](https://www.pyannote.ai/blog/introducing-live-1-streaming-diarization)
- NVIDIA's `multitalker-parakeet-streaming-0.6b-v1` uses a Sortformer diarizer and lists `att_context_size` latencies of 0.08 s, 0.16 s, 0.56 s, 1.12 s (80 ms frames); its multitalker evaluation used 1.12 s. — [nvidia/multitalker-parakeet-streaming-0.6b-v1](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1)

### Inferences
- For "label appears in under 1 s while the person is still talking", Nemotron-3-Diarization at the 0.64 s or 0.32 s config is the only open option that is both sub-second and near-offline accuracy; Sortformer v2.1 / LS-EEND are ~1 s. The 0.32 s config costs ~2 DER points on AMI-SDM vs offline (12.95 vs 11.14).
- Streaming EEND models output per-frame activity for speaker *slots*, not sentence labels. The app would map each saved sentence to the slot with the most overlapping active frames (the approach several Mac apps use). The slot IDs are stable within a session (arrival order), which fits the owner's "tag who was speaking" workflow.
- Sortformer v2.1's CoreML low-latency variant at only 5.7x RTFx on an M4 Max suggests the streaming step compute is non-trivial on Apple hardware; a 0.5 s audio frame would still be processed in ~0.1 s, which is fine, but it competes for the same GPU/ANE as Whisper.
- On an M4 16 GB, PyTorch MPS for Nemotron-3 (verified working) is the fastest path; a CoreML/MLX port would avoid PyTorch's memory overhead but none was found for Nemotron-3 specifically (Soniqo appears to have one internally, see gaps).

### Gaps
- No measured end-to-end (audio-in to label-out) latency for Nemotron-3 or Sortformer on Apple Silicon; only GPU RTF and input-buffer latency.
- Soniqo's benchmark lists "Nemotron 3 MLX" and "Nemotron 3 CoreML INT8" exports but no public repo for those exports was found; their speech-swift repo lists Nemotron only for ASR.
- No DER-vs-latency curve for diart itself; diart's maintenance status (last release) was not visible.
- Whether Nemotron-3-Diarization streaming mode works through Hugging Face Transformers on MPS (the Mac test only ran batch) is unconfirmed.

---

## Key question 3: Speaker embedding quality for short (<1 s) and far-field utterances; minimum segment length; thresholds; techniques (overlapping windows, averaging, enrollment)

### Takeaway
Published short-duration EERs roughly double from full-length to 2 s (ERes2NetV2 0.61% → 1.48%, ECAPA 0.82% → 1.95%) and no paper reports 1 s trials, which is why diarization systems use 1.5 s (or 3.2 s) sliding windows with 0.25–0.5 s shifts and averaging rather than per-utterance embeddings; thresholds are always tuned per dataset (0.6 in one DIHARD system, 0.7–0.85 in FluidAudio's streaming configs), not fixed at 0.4.

### Cited Findings
- Short-duration EER on VoxCeleb1-O (3D-Speaker toolkit, test utterances cropped to 3 s / 2 s, shorter ones duplicated, enrollment full length): ERes2NetV2 0.98% / 1.48%; ECAPA-TDNN 1.27% / 1.95%; ResNet34 1.47% / 2.12%; ERes2Net 1.89% / 3.28%; MFA-Conformer 1.84% / 2.71%. On Vox1-H (hard): ERes2NetV2 2.06% / 2.98%, ECAPA 2.59% / 3.71%, ResNet34 2.68% / 3.78%. Training used 3 s random crops, MUSAN noise 0–15 dB SNR, RIR reverberation, speed perturbation 0.9x/1.1x; 192-dim embeddings, cosine scoring, no score normalization. — [ERes2NetV2, arXiv 2406.02167](https://arxiv.org/html/2406.02167v1)
- ERes2NetV2 is explicitly a short-duration model: it argues that ECAPA-TDNN and CAM-family models' "efficacy notably diminishes when verifying short utterances". — [ERes2NetV2 abstract](https://arxiv.org/abs/2406.02167)
- DIHARD III winning-class system (DKU-Duke-Lenovo): 1.5 s embedding windows with 0.25 s shift at inference (0.75 s in training); merge threshold 0.6 tuned on dev; overlap-detection threshold tuned separately. — [arXiv 2102.03649](https://arxiv.org/pdf/2102.03649)
- "1.5 s windows with 0.5 s shift" is called the common setup; the same paper argues very small windows "carry too little speaker information and produce unreliable embeddings" and proposes 3.2 s windows with overlapping embeddings averaged within each section. — [arXiv 2211.04060](https://arxiv.org/pdf/2211.04060.pdf)
- FluidAudio's offline default uses "min duration 1.0 s" for speaker segments (DER 15.1% VoxConverse) vs "min duration 0 s" for max accuracy (13.9%); its streaming configs use cosine thresholds of 0.7 (10 s chunks), 0.8 (5 s chunks), 0.85 (3 s chunks). — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks)
- The ETH benchmark found segments under 0.5 s cause under 5% of DER and the average missed segment is ~350 ms; the Kili guide adds that in one listening test only 2 of 10 human reviewers correctly attributed a 0.41 s "hmm", and that filler sounds made up 9.04% of speech time. — [arXiv 2509.26177](https://arxiv.org/html/2509.26177v1); [Kili guide](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026)
- Speaker-splitting bias reported in the Kili guide (single-speaker test): correct single-speaker detection 90.98% (US accent), 83.48% (African), 68.37% (Singaporean); male voices were over-split 10.49% vs 5.84% for female voices. — [Kili guide](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026)
- Far-field: only AliMeeting "far" gives a paired near/far number: Nemotron-3 6.40% near vs 10.47% far (offline), 7.19% vs 11.60% at 0.32 s; Sortformer v2.1 11.73% near vs 13.55% far; DiariZen 10.8% far. AMI SDM (single distant mic) vs IHM (headset): pyannote community-1 19.9 vs 17.0; Nemotron-3 11.14 vs 9.25. — [nemotron-3-diarization](https://huggingface.co/nvidia/nemotron-3-diarization); [sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1); [community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1); [DiariZen](https://github.com/BUTSpeechFIT/DiariZen)
- Enrollment of known voices: FluidAudio recommends its pyannote/WeSpeaker pipeline (not the EEND models) when you need "reliable pre-enrollment", a speaker database, and per-speaker purge/update; it exposes embedding extraction for identification. — [FluidInference/FluidAudio](https://github.com/FluidInference/FluidAudio)
- The pyannote community-1 pipeline has an `exclusive_speaker_diarization` output specifically for aligning speaker turns to transcript timestamps. — [community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1)

### Inferences
- Embedding a whole short sentence (<1 s) with titanet_small at a fixed 0.4 cosine threshold is operating below the shortest condition any paper evaluates (2 s), so mislabels on short lines are expected, not a bug. Practical mitigations from the literature: never embed under ~1.5 s (pad by borrowing neighbouring audio from the same VAD region, or hold the label until 1.5 s of that speaker's audio exists), average overlapping-window embeddings across the sentence, and tune the threshold on a few recorded meetings rather than fixing 0.4.
- A far-field, quiet speaker who is split into several clusters is the textbook symptom of embeddings whose cosine spread within one speaker exceeds the threshold margin; ERes2NetV2 or WeSpeaker ResNet34-LM (trained with RIR/noise augmentation) should reduce but not remove it. End-to-end models avoid the threshold altogether.
- Enrollment (a saved embedding per known colleague, averaged over several minutes of their speech) would fix the "same person changes voice" split for recurring attendees and is cheap to add on top of any pipeline, since both sherpa-onnx and FluidAudio expose embedding extraction.

### Gaps
- No paper reports EER at 1 s or 0.5 s for any current embedding model; the shortest condition found is 2 s.
- No source gives a recommended cosine threshold for titanet_small specifically; thresholds are dataset-tuned.
- No public numbers on diarization accuracy for "phone in the middle of a table" audio beyond AMI-SDM / AliMeeting-far proxies.

---

## Key question 4: Joint STT + diarization ("speaker-attributed ASR") models that output who-said-what from one model, and whether any run on Apple Silicon

### Takeaway
No open single model that both transcribes and labels speakers was found running on Apple Silicon in late 2026; the closest is NVIDIA's Multitalker-Parakeet (0.6B, needs an external Sortformer diarizer and one model instance per speaker, CUDA examples only), while the Whisper-with-speaker-tokens line (Whisper-TAD, DiCoW/SA-DiCoW, "Prompting Whisper") is research code without Mac ports. Kyutai STT does not do diarization despite some third-party listings.

### Cited Findings
- `nvidia/multitalker-parakeet-streaming-0.6b-v1`: 600M params, NVIDIA Open Model License, FastConformer-Transformer on a NEST encoder; requires one model instance per speaker, each fed the same mono 16 kHz mix plus speaker-activity signals from a diarizer (`diar_streaming_sortformer_4spk-v2.1` in the example); output in SegLST format. cpWER-type figures with the Sortformer v2 diarizer: AMI IHM 21.26, AMI SDM 37.44, CH109 15.81, Mixer 6 23.81 (at 1.12 s latency). Code examples use CUDA; CPU/MPS support not stated. — [nvidia/multitalker-parakeet-streaming-0.6b-v1](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1)
- A community GGUF port of multitalker-parakeet ships only the single-speaker path; "the multitalker machinery (external Sortformer diarization, per-speaker instances, speaker-tagged SegLST output) is not" included. — [handy-computer GGUF port](https://huggingface.co/handy-computer/multitalker-parakeet-streaming-0.6b-v1-gguf)
- NVIDIA Canary models are documented as encoder-decoder ASR/translation with punctuation for 25 EU languages; no speaker tagging is listed. — [NeMo featured models](https://docs.nvidia.com/nemo/speech/latest/asr/featured_models.html)
- Kyutai `stt-2.6b-en`: CC-BY-4.0, ~2.6B params, 2.5 s delay streaming, runs via the `moshi` package or Transformers ≥4.53; the model card does not mention speaker diarization or speaker labels. A third-party directory claims it does diarization; this is not supported by the card. — [kyutai/stt-2.6b-en](https://huggingface.co/kyutai/stt-2.6b-en); claim at [localclaw.io](https://localclaw.io/tts/kyutai-stt-2.6b) (unverified aggregator)
- Whisper-with-speaker-tokens research: Whisper-TAD adds up to five speaker tokens plus a no-speaker token and trains ASR+diarization jointly (2024). — [ACL 2024.clib-1.3](https://aclanthology.org/2024.clib-1.3.pdf)
- DiCoW conditions Whisper on frame-level diarization outputs (external diarizer) rather than learning speaker identity. — [arXiv 2409.09543](https://www.arxiv.org/pdf/2409.09543)
- SA-DiCoW (Oct 2025) fine-tunes Whisper with serialized output training and speaker-aware timestamp tokens so each segment carries a speaker label and onset; speaker labels still come from an external diarizer. — [arXiv 2510.03723](https://arxiv.org/pdf/2510.03723)
- "Prompting Whisper for Joint Speech Transcription and Diarization" (May 2026, in progress) fine-tunes Whisper with speaker-labelled prompts and reports more consistent speaker IDs across chunks of long-form audio. — [arXiv 2605.05231](https://arxiv.org/abs/2605.05231)
- A 2026 speech-LLM paper (TagSpeech) outputs transcription, speaker and timestamps from one LLM; a March 2026 paper notes chunk-wise inference lets speaker tags permute across chunks unless identity is tracked globally. — [arXiv 2603.10468](https://arxiv.org/pdf/2603.10468); [arXiv 2604.11269](https://arxiv.org/pdf/2604.11269)
- pyannoteAI's position: "STT models often struggle with overlapped speech and short backchannels, while pyannote excels at detecting these nuances"; they recommend a separate diarizer plus STT. — [pyannoteAI community-1 blog](https://pyannote.ai/blog/community-1)
- WhisperX has no native diarizer; it calls pyannote and inherits that license. — [Kili guide](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026)

### Inferences
- For this project (faster-whisper small.en already in place), a separate streaming diarizer feeding speaker labels to each sentence is the realistic design; joint models would replace the STT, need CUDA, and in the Multitalker-Parakeet case need N model instances (N × 600M params), which does not fit a 16 GB Mac already holding an 8B LLM.
- The joint-model research direction mostly still depends on an external diarizer (DiCoW, SA-DiCoW, Multitalker-Parakeet), so the diarizer quality question from key questions 1–2 remains the deciding factor either way.

### Gaps
- No "WhisperD" model was found under that name.
- No evidence of Meta or other open multi-talker ASR models with Apple Silicon ports in 2025–2026 results.
- No cpWER numbers for any joint model on Apple hardware.

---

## Key question 5: Apple on-device capabilities (iOS 26 / macOS 26 SpeechAnalyzer) for diarization or speaker-change detection

### Takeaway
Apple's SpeechAnalyzer (iOS/macOS 26) provides on-device transcription but no speaker diarization or speaker-change API, nothing was announced for it at WWDC 2026, and Mac developers fill the gap with third-party CoreML libraries (mainly FluidAudio).

### Cited Findings
- A June 2026 Apple Developer Forums thread states SpeechAnalyzer "doesn't support speaker attribution (diarization) in macOS/iOS 26", that the WWDC 2026 session catalog mentions no diarization, and that the author plans to use FluidAudio instead; the thread has 0 replies (no Apple response). — [Apple Developer Forums thread 829621](https://developer.apple.com/forums/thread/829621)
- A 2026 SpeechAnalyzer-vs-Whisper comparison marks speaker diarization as unsupported for SpeechAnalyzer: "None of them do speaker diarization — you bolt that on yourself." — [rohitraj.tech, 2026](https://rohitraj.tech/notes/apple-speechanalyzer-vs-whisper-on-device-stt-2026)
- An open-source macOS menu-bar app pairs SpeechAnalyzer for transcription with FluidAudio for diarization, assigning each transcript segment "the speaker ID with the most time overlap". — [swift-scribe listing](https://awesome.ecosyste.ms/projects/github.com%2Ffluidinference%2Fswift-scribe)
- Argmax (WhisperKit) markets diarization in its Pro SDK as an alternative. — [Argmax blog](https://www.argmaxinc.com/blog/apple-and-argmax)

### Inferences
- Nothing in Apple's framework helps this project's speaker problem; iPhone-side diarization would need a CoreML model (FluidAudio supports iOS), but given the Mac Mini does all heavy work and the audio already streams there, Mac-side diarization is the simpler path.

### Gaps
- No Apple documentation was found that even mentions speaker change detection; the absence is inferred from developer reports, not an Apple statement.

---

## Key question 6: Practical cost on Apple Silicon, Python availability, ONNX/CoreML/MLX ports, licenses, and how local meeting apps do diarization

### Takeaway
Everything relevant has a Mac path: pyannote/community-1 runs in PyTorch on MPS (~20–25x real time) or via CoreML (65–122x) but is gated; Sortformer v2.1 and LS-EEND have CoreML ports (Swift-first, Python only via scripts); Nemotron-3-Diarization runs in PyTorch/Transformers on MPS on an M4 16 GB at ~260x real time with a permissive license. Local Mac meeting apps (MacWhisper, Whisper Notes, OpenWhispr, FluidAudio-based apps) all use pyannote-class pipelines and users report the same over-splitting the owner sees.

### Cited Findings

**Speed / memory on Apple Silicon**
- pyannote community-1 in PyTorch: 1.5–2x RTFx on CPU, 20–25x on MPS; FluidAudio's CoreML/ANE version 65–122x (M4 Pro 48 GB). — [FluidAudio benchmarks](https://docs.fluidinference.com/reference/benchmarks)
- A 2026 paper reports a pyannote-based pipeline at RTF ~0.061 on MPS (one hour in ~3.7 min), chip unstated. — [arXiv 2606.08505](https://arxiv.org/html/2606.08505)
- pyannote issue: a 45-min video took ~24 min with speaker-diarization-3.0 on MPS but ~3.3 min with 3.1. — [pyannote-audio issue #1626](https://www.github.com/pyannote/pyannote-audio/issues/1626)
- Nemotron-3-Diarization on M4 16 GB via Transformers+MPS: 27 min audio in 6.16 s (262x), load <1 s; memory not measured. — [DevelopersIO](https://dev.classmethod.jp/articles/nemotron-3-diarization-local-mac/)
- Senko (CAM++ pipeline, CoreML): 1 h of audio in 7.7 s on an M3. — [narcotic-sh/senko](https://github.com/narcotic-sh/senko)
- Sortformer v2.1 CoreML: ~5.7x RTFx low-latency streaming, ~125x offline on an M4 Max. — [aoiandroid CoreML README](https://huggingface.co/aoiandroid/diar-streaming-sortformer-coreml/blob/main/README.md)
- Model sizes relevant to RAM: Nemotron-3-Diarization 99.2M params; Sortformer v2.1 117M; sherpa-onnx embedding ONNX files 22–111 MB (titanet_small 38.4 MB, titanet_large 96.7 MB, WeSpeaker ResNet34-LM 25.3 MB, CAM++ 27.9 MB, ERes2NetV2 68.1 MB). — [nemotron-3-diarization](https://huggingface.co/nvidia/nemotron-3-diarization); [sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1); [sherpa-onnx assets](https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/speaker-recongition-models)

**Ports and Python availability**
- FluidAudio: Apache-2.0 Swift/CoreML SDK for macOS and iOS; offline = pyannote community-1 (powerset segmentation + WeSpeaker + VBx) on CoreML; streaming = LS-EEND (recommended), Sortformer (NVIDIA Open Model License), pyannote 3.1 online (legacy). **No official Python SDK**; Senko uses its segmentation CoreML model from Python; React Native and Rust/Tauri wrappers exist. — [FluidInference/FluidAudio](https://github.com/FluidInference/FluidAudio)
- Pyannote community-1 CoreML bundle (community conversion): on a 5-file VoxConverse dev subset, 4.65% DER with 0.25 s collar, matching the upstream PyTorch/MPS run. — [aufklarer/Pyannote-Community-1-CoreML](https://huggingface.co/aufklarer/Pyannote-Community-1-CoreML)
- Sortformer and LS-EEND CoreML ports: see key question 2 (Swift via FluidAudio; LS-EEND port needs a custom stateful driver loop; both CoreML-only, not ONNX/PyTorch). — [aoiandroid sortformer](https://huggingface.co/aoiandroid/diar-streaming-sortformer-coreml/blob/main/README.md); [FluidInference/ls-eend-coreml](https://huggingface.co/FluidInference/ls-eend-coreml/blob/main/README.md)
- soniqo/speech-swift: Swift toolkit running models on Apple Silicon via MLX and CoreML (ASR, TTS, diarization); Nemotron listed for streaming ASR, with a separate diarization pipeline. — [soniqo/speech-swift](https://github.com/soniqo/speech-swift)
- diart: Python 3.10–3.12, MIT, CPU/CUDA benchmarks only, needs HF token for default pyannote models. — [juanmc2005/diart](https://github.com/juanmc2005/diart)
- DiariZen: Python 3.10, CUDA 12.1 build, weights non-commercial. — [BUTSpeechFIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen)

**Licenses (summary from sources above)**
- pyannote.audio code MIT; community-1 weights CC-BY-4.0, gated by HF token. — [community-1 card](https://huggingface.co/pyannote/speaker-diarization-community-1); [pyannoteAI blog](https://pyannote.ai/blog/community-1)
- Sortformer v1 CC-BY-NC-4.0; Streaming Sortformer v2 CC-BY-4.0 (Kili) / v2.1 "NVIDIA Open Model License" (model card); Nemotron-3-Diarization OpenMDW v1.1 (commercial OK); DiariZen weights CC-BY-NC-4.0; LS-EEND MIT; diart MIT; FluidAudio Apache-2.0; Senko MIT. — [Kili guide](https://kili-technology.com/blog/speaker-diarization-models-guide-benchmarks-and-failure-modes-2026); [sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1); [nemotron-3-diarization](https://huggingface.co/nvidia/nemotron-3-diarization); [DiariZen](https://github.com/BUTSpeechFIT/DiariZen); [ls-eend-coreml](https://huggingface.co/FluidInference/ls-eend-coreml/blob/main/README.md); [diart](https://github.com/juanmc2005/diart); [FluidAudio](https://github.com/FluidInference/FluidAudio); [senko](https://github.com/narcotic-sh/senko)

**How local Mac meeting apps do it and what they report**
- MacWhisper 12 added on-device "automatic speaker recognition" as a paid feature; users transcribe first, then name the detected speakers. — [heise](https://heise.de/-10322414)
- Reviews of MacWhisper's diarization: "a bit spotty", three speakers sometimes detected as five; another review lists it as pyannote-based and notes the beta "sometimes splits one speaker into multiple people". — [VoiceDash comparison](https://voicedash.ai/?p=14550); [Spokenly comparison](https://spokenly.app/blog/wispr-flow-vs-superwhisper-vs-macwhisper) (vendor comparison pages, low authority)
- Whisper Notes runs pyannote community-1 converted to CoreML and self-reports 96.7% frame-level attribution on one English podcast, with ground truth from a cloud service. — [Whisper Notes blog](https://whispernotes.app/blog/whisper-speaker-diarization)
- OpenWhispr describes its local pipeline as VAD → segmentation → speaker embedding → clustering → merge with transcript, and distinguishes diarization from speaker recognition (matching stored voice profiles). — [OpenWhispr blog](https://openwhispr.com/blog/local-speaker-diarization)
- Meetily (MIT) runs Whisper/Parakeet locally; a comparison calls its diarization "rough" and pre-release. — [char.com blog](https://char.com/blog/local-ai-meeting-notes)
- VoiceInk is listed in FluidAudio's showcase as Parakeet-based transcription; no diarization found. — [FluidAudio showcase via search](https://docs.fluidinference.com/introduction)
- swift-scribe (open source) = SpeechAnalyzer + FluidAudio, assigning each transcript segment the speaker with the most time overlap. — [swift-scribe listing](https://awesome.ecosyste.ms/projects/github.com%2Ffluidinference%2Fswift-scribe)
- A community fine-tune of Sortformer ("Audar-Diarization-V1") self-reports ~22% macro DER across 8 corpora; not NVIDIA numbers. — [audarai/Audar-Diarization-V1](https://huggingface.co/audarai/Audar-Diarization-V1)

### Inferences
- For a Python/FastAPI server the realistic options are (a) keep sherpa-onnx but swap to a stronger embedding ONNX (WeSpeaker ResNet34-LM 25 MB, CAM++ 28 MB, ERes2NetV2 68 MB) plus windowing/averaging, which needs no new dependency; or (b) add PyTorch + Transformers to run Nemotron-3-Diarization on MPS, which is a new heavy dependency (PyTorch is several GB on disk) but is the only Python-reachable end-to-end streaming diarizer with 8 speakers and sub-second latency verified on an M4 16 GB. Option (b) must be checked against the "ask before adding a new dependency" rule.
- RAM: a ~100M-parameter model in fp32 is ~0.4 GB of weights; with PyTorch/MPS runtime overhead a few GB total is plausible, which should coexist with faster-whisper small.en and an 8B Q4 LLM (~5 GB) in 16 GB, but this is unmeasured.
- The Mac apps' reported failure ("one speaker split into several") on pyannote-class pipelines matches the owner's experience, reinforcing that the fix is a model-class change rather than threshold tuning.

### Gaps
- No peak-RAM measurements for any diarizer on Apple Silicon were found.
- Hyprnote's diarization method could not be determined from any source.
- No ONNX export of Nemotron-3-Diarization or Sortformer v2.1 for sherpa-onnx was found; the Apple ports are CoreML (Swift-first), and the Python path for Nemotron-3 is PyTorch/Transformers.
- Whether Transformers now has released (non-main-branch) support for Nemotron-3-Diarization as of Nov 2026 was not confirmed.
