# Technical Debt & Implementation Gaps

Tracked gaps in `transcribe-rs` where the underlying model architectures support a capability (or upstream `transcribe.cpp` exposes it) but it is not yet wired across all families or crates. For architectural/training limits that cannot be fixed in code, see [ASR-FAMILIES.md](ASR-FAMILIES.md).

## Missing Model Families (Outside `transcribe.cpp`)

All 25/25 `transcribe.cpp` families plus `wav2vec2` (Rust-only) are implemented.

- **`omniASR`:** Not yet implemented (not in `transcribe.cpp` either).

## `RunParams` / `Transcript` Options Missing vs `transcribe.cpp`

| Option | Affected families | Current gap |
|---|---|---|
| `pnc` (`on/off/default`) | `parakeet`, `canary`, `cohere`, `cohere_v2` | Fixed to model default; no per-run toggle in `RunParams` or CLI |
| `itn` (`on/off/default`) | `parakeet`, `sensevoice`, `funasr_nano` | Fixed to model default; no per-run toggle in `RunParams` or CLI |
| `diarize` (`on/off/default`) | `parakeet`, `granite`, `moss` | Fixed to model default; no per-run toggle in `RunParams` or CLI |
| `target_language` | `canary`, `granite` (4.1-2b), `voxtral` | Only `language` + `Task::Translate` exists; no explicit target language |
| `keep_special_tags` / `raw_text` | `canary`, `parakeet`, `sensevoice` (+ global `raw_text`) | Not exposed in `RunParams` / `Transcript` |
| `transcript_style` | Style-capable families | Not exposed in `RunParams` |

## Per-Family Extension Knobs (`include/transcribe/<family>.h`)

| Family | Upstream header | Missing knobs |
|---|---|---|
| `whisper` | `whisper.h` | `prompt_tokens`, `prompt_condition` (`FIRST_SEGMENT`/`ALL_SEGMENTS`), `max_prev_context_tokens`, `temperature_inc`, `compression_ratio_thold`, `logprob_thold`, `no_speech_thold`, `seed`, `max_initial_timestamp`, `whisper_chunk_trace` |
| `parakeet` (streaming) | `parakeet.h` | `att_context_right` (cache-aware lookahead), `left_ms` / `chunk_ms` / `right_ms` (buffered streaming) |
| `voxtral_realtime` | `voxtral_realtime.h` | `num_delay_tokens` (80–1200 / 2400 ms), `min_decode_interval_ms` |
| `moonshine_streaming` | `moonshine_streaming.h` | `min_decode_interval_ms` |

## Inference & Decoding

- **Lockstep batching (`--batch N` / `Session::run_batch`):** Wired for `qwen3_asr`, `funasr_nano`, `canary_qwen`, `moss`, `granite`, `voxtral`, and `canary`. Remaining autoregressive decoders (`whisper`, `cohere`, `cohere_v2`, `moonshine`) still fall back to sequential execution.
- **Beam search (`RunParams::beam_width`):** Exposed in `transcribe-core/src/session.rs`, but all decoders currently run greedy.
- **Repetition penalty (`RunParams::repetition_penalty`):** Exposed in `RunParams`, but not applied by any decoder.
- **Temperature sampling (`RunParams::temperature`):** Only wired in `whisper`; other autoregressive decoders run greedy.
- **Speculative decoding (`RunParams::spec_drafts`):** Implemented only in `voxtral_realtime`; other autoregressive decoders do not use it yet.
- **Vocabulary / phrase boosting (`RunParams::phrases`):** Wired for `parakeet` (TDT/RNN-T), `whisper`, `qwen3_asr`, `granite`, and `funasr_nano` (and `moss` in progress). Missing in other CTC/RNN-T families (`gigaam`, `wav2vec2`, `medasr`, `granite5_ctc`) and prompt-capable LLMs (`voxtral`, `canary_qwen`).

## Timestamps & Token Output

- **Whisper word timestamps:** `whisper` currently emits segment timestamps only; cross-attention DTW word alignment is not implemented.
- **Token-level output:** `TimestampKind::Token` exists in `transcribe-core`, but `Transcript` does not store token rows.

## Training (LoRA / QLoRA)

- **`transcribe-lora train` coverage (`crates/transcribe-models/src/lora_train.rs`):** Covers 19 families across CE, CTC, and TDT/RNN-T. Among ASR families, only `voxtral_realtime` (frame-aligned token targets) is not trainable yet.

## Performance

- **Burn `load_linear_t` vs `FastLinear`:** Remaining `load_linear_t` layers in `cohere`, `parakeet`, `canary`, `voxtral_realtime`, `moonshine_streaming`, `funasr_nano`, `moonshine`, `sensevoice`, `cohere_v2`, and `voxtral` account for the largest remaining CPU speed/RSS gaps against `transcribe.cpp`.

## C API (`crates/transcribe-capi`)

- **Missing exports from `transcribe.h`:** Streaming (`StreamSession`), token-level output, device enumeration (`devices`), family-specific extensions, and non-ASR entry points (`vad`, `diarize`, `langid`, `turn`) are not exported yet.
