# Technical Debt & Implementation Gaps

Tracked gaps in `transcribe-rs` where the underlying model architectures support a capability (or upstream `transcribe.cpp` exposes it) but it is not yet wired across all families or crates. For architectural/training limits that cannot be fixed in code, see [ASR-FAMILIES.md](ASR-FAMILIES.md).

## Missing Model Families (Outside `transcribe.cpp`)

All 25/25 `transcribe.cpp` families plus `wav2vec2` and `omniasr` (Rust-only) are implemented. omniASR covers every published size (`hf-audio/omniasr-{ctc,llm}-*`, `scripts/convert-omniasr.py`); none is missing.

- **`omniasr` timestamps:** segment level per 30 s chunk only (an LLM decoder emits no frame alignment; word times would need a CTC/forced-alignment pass).

## Behind transcribe.cpp

Found by the side-by-side audit in [COMPARISON.md](COMPARISON.md):

- **`parakeet` multitalker diarization:** C++ `run_multitalker` (per-speaker runs driven by the embedded diarizer, `TRANSCRIBE_FEATURE_DIARIZATION`) is not ported.
- **`granite` transcript prefix:** the *-plus* checkpoints' `prefix_text` (`stt.capability.transcript_prefix`) is not wired.
- **Batched encoder:** `parakeet`, `gigaam`, `medasr`, `sensevoice`, `granite5_ctc`, `moonshine_streaming` and `voxtral_realtime` have a C++ `run_batch` hook; here `run_batch` runs their clips one by one (same results, lower throughput).

## C API

- **`transcribe_session_get_limits`:** reports `effective_n_ctx` from the GGUF decoder context; `effective_max_audio_ms` and `max_kv_bytes` are left 0 (not derived per family), which the header reads as "no limit / no KV cache".
- **Stage timings:** `mel_ms` / `encode_ms` are 0; their time is inside `decode_ms` (the families do not report stages separately).

## Inference & Decoding

- **Speculative decoding (`RunParams::spec_drafts`):** On by default in `voxtral_realtime` (1-gram lookup; most of its stream is `[STREAMING_PAD]`). The shared Qwen3 decoder (`qwen3_asr`, `granite`, `voxtral`, `funasr_nano`, `moss`, `canary_qwen`, `omniasr`) takes it opt-in (`--spec-drafts K`, single clip, greedy) with n-gram prompt-lookup drafting: output is byte-identical, but measured acceptance on plain speech is ~10 % (Qwen3-ASR-0.6B, `dots.wav`: k=2 +5 %, k=4 +12 % wall time), so it stays off by default and is not wired into the encoder-decoder families. A real win needs a paired draft model (e.g. Qwen3-ASR-0.6B drafting for 1.7B, same tokenizer).
