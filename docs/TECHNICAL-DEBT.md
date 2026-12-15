# Technical Debt & Implementation Gaps

Tracked gaps in `transcribe-rs` where the underlying model architectures support a capability (or upstream `transcribe.cpp` exposes it) but it is not yet wired across all families or crates. For architectural/training limits that cannot be fixed in code, see [ASR-FAMILIES.md](ASR-FAMILIES.md).

## Missing Model Families (Outside `transcribe.cpp`)

All 25/25 `transcribe.cpp` families plus `wav2vec2` (Rust-only) are implemented.

- **`omniASR`:** CTC models run through `wav2vec2` (300M/1B `Wav2Vec2ForCTC` conversions; 300M-v2 EXACT vs `transformers` on 10 languages). Open: a converter for raw fairseq2 checkpoints (3B/7B CTC have no HF conversion) and the omniASR-LLM variants (wav2vec2 encoder + LLaMA decoder, a new family).

## C API

- **`transcribe_session_get_limits`:** reports `effective_n_ctx` from the GGUF decoder context; `effective_max_audio_ms` and `max_kv_bytes` are left 0 (not derived per family), which the header reads as "no limit / no KV cache".
- **Stage timings:** `mel_ms` / `encode_ms` are 0; their time is inside `decode_ms` (the families do not report stages separately).

## Inference & Decoding

- **Speculative decoding (`RunParams::spec_drafts`):** On by default in `voxtral_realtime` (1-gram lookup; most of its stream is `[STREAMING_PAD]`). The shared Qwen3 decoder (`qwen3_asr`, `granite`, `voxtral`, `funasr_nano`, `moss`, `canary_qwen`) takes it opt-in (`--spec-drafts K`, single clip, greedy) with n-gram prompt-lookup drafting: output is byte-identical, but measured acceptance on plain speech is ~10 % (Qwen3-ASR-0.6B, `dots.wav`: k=2 +5 %, k=4 +12 % wall time), so it stays off by default and is not wired into the encoder-decoder families. A real win needs a paired draft model (e.g. Qwen3-ASR-0.6B drafting for 1.7B, same tokenizer).
