# Supported ASR Families & Capabilities

All ASR families run on CPU (AVX2/AVX-512) and, except `tinyasr`, GPU (Vulkan/Metal), load quantized GGUF weights, apply LoRA adapters at inference (`--lora`, unmerged on quantized/half weights), and support windowed streaming (`Streamer` / LocalAgreement-2) when native streaming is unavailable.

## ASR Capability Matrix

| Family (`general.architecture`) | Architecture | Timestamps | Native stream | Language / Translate | Prompt / Vocab / Prefix / Instruct | Extras (PNC / ITN / Diar / Spec) | Lockstep batch | LoRA train |
|---|---|---|:---:|---|---|---|:---:|:---:|
| `whisper` | Mel + Enc-Dec Transformer | Segment*, Word (cross-attention DTW), Token | — | Multi (99) + Translate | Prompt, Vocab, Prefix | `--condition-on-prev`, family ext (`WhisperRunExt`, chunk traces) | Yes | Yes |
| `parakeet` | FastConformer + TDT / RNN-T / CTC | Word, Token | Yes* (cache-aware, buffered sliding window) | Multi* | Vocab (phrase boost on TDT/RNN-T), Prompt* | PNC*, ITN*, Diar* (multitalker bundle: embedded Sortformer + per-speaker kernel passes) | — | Yes |
| `canary` | FastConformer + AED Transformer | — | — | Multi + Translate | Prefix (`canary2` only) | PNC | Yes | Yes |
| `canary_qwen` | FastConformer + Qwen3-1.7B LLM | — | — | Fixed | Vocab | Abort, Spec (opt-in) | Yes | Yes |
| `qwen3_asr` | Conv2d + Transformer + Qwen3 LLM | — | — | Multi (`-l`) | Prompt, Vocab | Windowed/Full attn, Abort, Spec (opt-in) | Yes | Yes |
| `cohere` (`cohere_asr`) | FastConformer + AR Transformer | — | — | Multi (`-l`) | — | PNC | Yes | Yes |
| `cohere_v2` | Conformer (RoPE) + AR + CTC aligner | Word | — | Multi (`-l`) | — | PNC | Yes | Yes |
| `granite` (`granite_speech`) | Conformer + LLM AR (4.0 / 4.1) | Word* | — | Translate (4.1-2b) | Vocab, Instruct, Prefix* (-plus) | Diar*, Abort, Spec (opt-in) | Yes | Yes |
| `granite_nar` (`granite_speech_nar`) | Conformer + Q-Former + NAR/NLE | — | — | Fixed | — | — | — | Yes |
| `granite5_ctc` (`granite_speech5_ctc`) | Conformer + TurboCTC | Word, Token | — | Fixed | Vocab (phrase boost) | — | — | Yes |
| `moonshine` | Conv1d raw PCM + AED Transformer | — | — | Fixed | — | — | Yes | Yes |
| `moonshine_streaming` | Sliding-window Enc + AR Dec | — | Yes | Fixed | — | Stream ext (`min_decode_interval_ms`) | — | Yes |
| `voxtral` | Whisper-v3 Enc + Llama/Ministral | — | — | Multi + Translate | Vocab, Instruct (`--task instruct --prompt`) | Spec (opt-in) | Yes | Yes |
| `voxtral_realtime` | Causal RoPE Enc + Ministral LM | — | Yes | Fixed | — | Speculative decoding (default on), stream ext (`num_delay_tokens`) | — | Yes (frame-aligned) |
| `sensevoice` | SAN-M NAR + CTC | Word | — | Multi (`-l`) | — | ITN | — | Yes |
| `funasr_nano` | SAN-M Enc + Adaptor + LLM | — | — | Multi (`-l`) | Vocab | ITN, Abort, Spec (opt-in) | Yes | Yes |
| `gigaam` | Conformer + CTC / RNN-T (v3/v4) | Word, Token | v4, Multilingual v2 | Multi* (`-l`) | Vocab (phrase boost) | stream ext (`future_context_ms`) | — | Yes |
| `medasr` | LASR-CTC Conformer (medical) | Word, Token | — | Fixed (EN) | Vocab (phrase boost) | — | — | Yes |
| `moss` | Whisper-Med + VQAdaptor + LLM | Segment | — | Fixed | Prompt, Vocab* | Joint diarization, Abort, Spec (opt-in) | Yes | Yes |
| `wav2vec2` *(Rust-only)* | CNN raw PCM + Transformer CTC (HF; also omniASR CTC) | Word, Token | — | Multi* (`-l`) | Vocab (phrase boost) | — | — | Yes |
| `omniasr` *(Rust-only)* | wav2vec2 encoder + Llama decoder (omniASR-LLM) | Segment (30 s chunks) | — | 1,600+ (`-l` ISO 639-1 / `xxx_Xxxx`, auto) | — | — | Yes | Yes |
| `tinyasr` *(Rust-only)* | Zipformer2 + RNN-T / TDT, beam 4 (audio.cpp GGUFs, `general.architecture = audiocpp`) | Word, Token | — | Multi (`-l`; not detected, English or the first of the pack by default) | — | CPU only; the Zapformer packs are not supported; longer audio is cut into segments of up to 20 s | — | — |

`*` Depends on model-variant capability flags stored in the GGUF metadata.

Common to every autoregressive decoder: `--temperature T` (0 = greedy; seeded, deterministic sampling), the abort callback with partial results, `Transcript::raw_text` (text before special-tag cleanup) and, with `--tokens` / `TimestampKind::Token`, per-token rows (`Transcript::tokens`: id, text, start, end, p) where the family has frame timing. "Spec (opt-in)": `--spec-drafts K` n-gram drafting on the shared Qwen3 decoder; output is identical to greedy but it is slower on plain speech, see [TECHNICAL-DEBT.md](TECHNICAL-DEBT.md).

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
- **Timestamps on pure LLM-ASR and unaligned AED models:** `qwen3_asr`, `funasr_nano`, `canary_qwen`, `voxtral`, `canary`, `cohere` (v1), and `moonshine` have no native timing tokens or CTC head; word timings require an external aligner (like `cohere_v2`'s CTC aligner) or cross-attention DTW with known alignment heads (as `whisper` does).
- **Prefix (`--prefix`):** Only meaningful for autoregressive decoders trained to continue a partial transcript (`whisper`, `canary2`), not CTC or NAR models.
- **`canary-180m-flash` and "ñ":** its Spanish sub-vocabulary has `▁añ`, `ño`, `ña`, `ñ`, and on most clips it writes "año". On some it emits `▁a` `▁o` instead (FLEURS es test `5690239332349956695.wav`: "del a o"), the same in Q8_0 and F32, with no `<unk>` and nothing dropped by the tokenizer: a model limit, not a decoding bug.

### Implementation gaps (technical debt)

Features supported by the underlying architectures but not yet wired in `transcribe-rs` are tracked separately in [TECHNICAL-DEBT.md](TECHNICAL-DEBT.md).
