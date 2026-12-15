# Supported ASR Families & Capabilities

All 20 ASR families run on CPU (`NdArray` + AVX2/AVX-512) and GPU (`wgpu` Vulkan/Metal/DX12), load quantized GGUF weights, apply LoRA adapters at inference (`--lora`, unmerged on quantized/half weights), and support windowed streaming (`Streamer` / LocalAgreement-2) when native streaming is unavailable.

## ASR Capability Matrix

| Family (`general.architecture`) | Architecture | Timestamps | Native stream | Language / Translate | Prompt / Vocab / Prefix / Instruct | Extras (PNC / ITN / Diar / Spec) | Lockstep batch | LoRA train |
|---|---|---|:---:|---|---|---|:---:|:---:|
| `whisper` | Mel + Enc-Dec Transformer | Segment* | — | Multi (99) + Translate | Prompt, Vocab, Prefix | `--condition-on-prev` | — | Yes |
| `parakeet` | FastConformer + TDT / RNN-T / CTC | Word | Yes* (chunked) | Multi* | Vocab (phrase boost on TDT/RNN-T), Prompt* | PNC*, ITN*, Diar* | — | — |
| `canary` | FastConformer + AED Transformer | — | — | Multi + Translate | Prefix (`canary2` only) | PNC | — | — |
| `canary_qwen` | FastConformer + Qwen3-1.7B LLM | — | — | Fixed | — | Abort | Yes | Yes |
| `qwen3_asr` | Conv2d + Transformer + Qwen3 LLM | — | — | Multi (`-l`) | Prompt, Vocab | Windowed/Full attn, Abort | Yes | Yes |
| `cohere` (`cohere_asr`) | FastConformer + AR Transformer | — | — | Multi (`-l`) | — | PNC | — | — |
| `cohere_v2` | Conformer (RoPE) + AR + CTC aligner | Word | — | Multi (`-l`) | — | PNC | — | — |
| `granite` (`granite_speech`) | Conformer + LLM AR (4.0 / 4.1) | Word* | — | Translate (4.1-2b) | Vocab, Instruct | Diar*, Abort | Yes | Yes |
| `granite_nar` (`granite_speech_nar`) | Conformer + Q-Former + NAR/NLE | — | — | Fixed | — | — | — | — |
| `granite5_ctc` (`granite_speech5_ctc`) | Conformer + TurboCTC | — | — | Fixed | — | — | — | — |
| `moonshine` | Conv1d raw PCM + AED Transformer | — | — | Fixed | — | — | — | — |
| `moonshine_streaming` | Sliding-window Enc + AR Dec | — | Yes | Fixed | — | — | — | — |
| `voxtral` | Whisper-v3 Enc + Llama/Ministral | — | — | Multi + Translate | Instruct (`--task instruct --prompt`) | — | — | — |
| `voxtral_realtime` | Causal RoPE Enc + Ministral LM | — | Yes | Fixed | — | Speculative decoding | — | — |
| `sensevoice` | SAN-M NAR + CTC | — | — | Multi (`-l`) | — | ITN | — | — |
| `funasr_nano` | SAN-M Enc + Adaptor + LLM | — | — | Multi (`-l`) | Vocab | ITN, Abort | Yes | Yes |
| `gigaam` | Conformer + CTC / RNN-T (v3/v4) | Word | — | Multi* (`-l`) | — | — | — | — |
| `medasr` | LASR-CTC Conformer (medical) | Word | — | Fixed (EN) | — | — | — | — |
| `moss` | Whisper-Med + VQAdaptor + LLM | Segment | — | Fixed | Prompt | Joint diarization, Abort | Yes | Yes |
| `wav2vec2` *(Rust-only)* | CNN raw PCM + Transformer CTC (HF) | Word | — | Multi* (`-l`) | — | — | — | — |

`*` Depends on model-variant capability flags stored in the GGUF metadata.

## Non-ASR Auxiliary Families

Six additional families complete the registry for speech pipeline roles:

| Family | Role | Notes |
|---|---|---|
| `silero_vad` | VAD | Frame-level speech segments (`transcribe vad`) |
| `smart_turn` | Turn detection | End-of-turn probability over last 8 s (`transcribe turn`) |
| `sava` | VAD + Turn | Causal 40 ms frame streaming |
| `sortformer` | Diarization | 17-layer NEST/FastConformer (`transcribe diarize`) |
| `nemotron3_diar` | Diarization | Streaming speaker cache + RoPE Transformer |
| `ecapa_tdnn` | Language ID | VoxLingua107 classifier (`transcribe langid`) |

## Why Unsupported Features Are Missing

### Architectural / training limits

These cannot be enabled in code without changing the underlying model or adding an auxiliary model:

- **Native streaming:** Requires an encoder trained causally or with chunked attention caches (`moonshine_streaming`, `voxtral_realtime`, chunked `parakeet`). Bidirectional encoders (`whisper`, `cohere`, `qwen3_asr`, `voxtral`, `canary`, `sensevoice`, `wav2vec2`, etc.) require full-window re-encoding (covered by `Streamer` / LocalAgreement-2).
- **Translate / Instruct / Multi-language / PNC / ITN / Diarization:** Determined by the checkpoint's training objectives, special tokens, and output heads.
- **Timestamps on pure LLM-ASR and unaligned AED models:** `qwen3_asr`, `funasr_nano`, `canary_qwen`, `voxtral`, `canary`, `cohere` (v1), and `moonshine` have no native timing tokens or CTC head; word timings require an external aligner (like `cohere_v2`'s CTC aligner) or cross-attention DTW.
- **Prefix (`--prefix`):** Only meaningful for autoregressive decoders trained to continue a partial transcript (`whisper`, `canary2`), not CTC or NAR models.

### Implementation gaps (technical debt)

Features supported by the underlying architectures but not yet wired in `transcribe-rs` are tracked separately in [TECHNICAL-DEBT.md](TECHNICAL-DEBT.md).
