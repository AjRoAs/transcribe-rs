# Technical Debt & Implementation Gaps

Tracked gaps in `transcribe-rs` where the underlying model architectures support a capability (or core plumbing already exists) but it is not yet wired across all families or crates. For architectural/training limits that cannot be fixed in code, see [ASR-FAMILIES.md](ASR-FAMILIES.md).

## Inference & Decoding

- **Lockstep batching (`--batch N` / `Session::run_batch`):** Only wired for the five LLM-ASR families sharing `qwen3_asr::decode_prepared` (`qwen3_asr`, `funasr_nano`, `canary_qwen`, `moss`, `granite`). Other autoregressive decoders (`whisper`, `voxtral`, `cohere`, `cohere_v2`, `canary`, `moonshine`) still fall back to sequential execution.
- **Abort callback (`RunParams::abort`):** Only polled in the five `decode_prepared` families. `whisper`, `voxtral`, `cohere_v2`, `canary`, `parakeet`, etc. ignore cancellation during decoding.
- **Beam search (`RunParams::beam_width`):** Exposed in `transcribe-core/src/session.rs`, but decoders currently run greedy.
- **Speculative decoding (`RunParams::spec_drafts`):** Implemented only in `voxtral_realtime`; other autoregressive decoders do not use it yet.
- **Vocabulary / phrase boosting (`RunParams::phrases`):** `transcribe_core::phrase_boost` (Aho-Corasick) is only hooked into `parakeet` (TDT/RNN-T). Other CTC/RNN-T families (`gigaam`, `wav2vec2`, `medasr`, `granite5_ctc`) and prompt-capable LLMs (`voxtral`, `canary_qwen`, `moss`) do not wire it yet.

## Timestamps

- **Frame-level CTC word timestamps:** `granite5_ctc` and `sensevoice` produce frame-level CTC emissions and could emit `Word` timestamps like `wav2vec2`, `medasr`, and `gigaam`, but currently do not.
- **Whisper word timestamps:** `whisper` currently emits segment timestamps only; cross-attention DTW word alignment is not implemented.

## Training (LoRA / QLoRA)

- **`transcribe-lora train` coverage (`crates/transcribe-models/src/lora_train.rs`):** Currently supports `whisper` and the five `PromptFamily` LLM-ASR models (`qwen3_asr`, `funasr_nano`, `canary_qwen`, `moss`, `granite`). Missing:
  - `voxtral` (LLM-ASR, needs `PromptFamily` or equivalent).
  - Other AED families (`canary`, `cohere`, `cohere_v2`, `moonshine`).
  - CTC / RNN-T / TDT training losses (`parakeet`, `gigaam`, `wav2vec2`, `medasr`, `granite5_ctc`, `sensevoice`).

## Performance

- **Conformer encoders on `FastLinear`:** `gigaam`, `parakeet`, `canary`, and `sortformer` still build conformer linears with Burn's `load_linear_t` instead of `FastLinear`, which accounts for the largest remaining CPU speed/RSS gaps against `transcribe.cpp`.

## C API (`crates/transcribe-capi`)

- **Missing exports from `transcribe.h`:** Streaming (`StreamSession`), token-level output, device enumeration (`devices`), and family-specific extensions are not exported yet.
