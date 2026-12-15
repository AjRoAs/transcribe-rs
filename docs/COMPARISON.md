# transcribe-rs vs transcribe.cpp — Capability Comparison

Side-by-side state of every family and runtime feature. Reference: `transcribe.cpp` at `fcdf11c` (release 0.6.0, *Add Cohere Transcribe 2*). Sources: the C++ per-family `src/arch/*/capabilities.cpp` + `set_feature(..)` calls in `model.cpp` (variant-gated flags) and the `.run_batch` vtable hooks; on the Rust side each family's `Session::supports` / `run_batch` and the CLI.

**Legend:** ✅ implemented · ⚠️ variant-dependent (GGUF capability flag) · ❌ not implemented · — not applicable (the model cannot do it) · **bold** = one side has it, the other does not.

## Runtime & tooling

| Area | transcribe.cpp | transcribe-rs |
|---|---|---|
| Language / tensor runtime | C++17 + ggml | Rust + burn 0.18 (custom fused CPU kernels) |
| CPU | ✅ ggml (AVX2/AVX-512/NEON) | ✅ NdArray + AVX2/AVX-512 kernels |
| GPU | ✅ Vulkan, Metal, CUDA, ROCm | ✅ wgpu (Vulkan / Metal / DX12) — ❌ **no CUDA / ROCm** |
| GGUF quantized weights | ✅ | ✅ (same files, interchangeable) |
| Quantizer tool | ✅ `transcribe-quantize` | ✅ `transcribe-tools quantize` |
| Benchmark tool | ✅ `transcribe-bench` | ✅ `transcribe-tools bench` |
| LoRA adapters at inference | ❌ | ✅ **unmerged on quantized / half weights (`--lora`)** |
| LoRA training | ❌ | ✅ **21 families (`transcribe-tools lora`)** |
| C API (`transcribe.h`) | ✅ native | ✅ `transcribe-capi`: all 171 functions of `transcribe.h` + `transcribe/*.h` link (drop-in `libtranscribe`) |
| Language bindings | ✅ Python, Swift, TypeScript, Rust | ❌ **none shipped** (the C API is the binding surface) |
| Native streaming | ✅ 3 families | ✅ same 3 families |
| Windowed streaming for any family | ❌ | ✅ **`Streamer` (LocalAgreement-2) over every ASR family** |
| VAD / diarize / langid / turn roles | ✅ | ✅ (CLI subcommands + C API roles) |
| Abort callback (partial results) | ✅ all families | ✅ all families |
| Temperature sampling | Whisper only (with fallback ladder) | ✅ **every autoregressive decoder** (seeded); Whisper with fallback ladder |
| Speculative decoding | `voxtral_realtime` | `voxtral_realtime` (default) + **opt-in n-gram drafting on the 7 shared-Qwen3-decoder families** |
| Per-token rows (`--tokens`) / raw text | ✅ | ✅ |

## Families: implementation status

| Family | Kind | transcribe.cpp | transcribe-rs | transcribe-rs verified against |
|---|---|:---:|:---:|---|
| `whisper` | Enc-Dec AED | ✅ | ✅ | transcribe.cpp |
| `parakeet` | FastConformer TDT / RNN-T / CTC | ✅ | ✅ | transcribe.cpp |
| `canary` | FastConformer AED | ✅ | ✅ | transcribe.cpp |
| `canary_qwen` | FastConformer + Qwen3 LLM | ✅ | ✅ | transcribe.cpp |
| `qwen3_asr` | Qwen3-ASR | ✅ | ✅ | transcribe.cpp |
| `cohere` | Cohere Transcribe v1 | ✅ | ✅ | transcribe.cpp |
| `cohere_v2` | Cohere Transcribe 2 | ✅ | ✅ | transcribe.cpp; transformers (EXACT) |
| `granite` | Granite Speech 4.0 / 4.1 | ✅ | ✅ | transcribe.cpp |
| `granite_nar` | Granite NAR | ✅ | ✅ | transcribe.cpp |
| `granite5_ctc` | Granite Speech 5 CTC | ✅ | ✅ | transcribe.cpp |
| `moonshine` | Moonshine | ✅ | ✅ | transcribe.cpp |
| `moonshine_streaming` | Moonshine streaming | ✅ | ✅ | transcribe.cpp |
| `voxtral` | Voxtral mini/small | ✅ | ✅ | transcribe.cpp |
| `voxtral_realtime` | Voxtral realtime | ✅ | ✅ | transcribe.cpp |
| `sensevoice` | SenseVoice | ✅ | ✅ | transcribe.cpp |
| `funasr_nano` | Fun-ASR nano | ✅ | ✅ | transcribe.cpp |
| `gigaam` | GigaAM v2–v4 | ✅ | ✅ | transcribe.cpp |
| `medasr` | MedASR | ✅ | ✅ | transcribe.cpp |
| `moss` | MOSS transcribe/diarize | ✅ | ✅ | transcribe.cpp |
| `wav2vec2` | HF `Wav2Vec2ForCTC`, omniASR CTC | ❌ | ✅ **Rust-only** | vs transformers (EXACT, 11 clips) |
| `omniasr` | omniASR-LLM | ❌ | ✅ **Rust-only** | vs transformers (EXACT, 11 clips) |
| `silero_vad` | VAD | ✅ | ✅ | transcribe.cpp |
| `smart_turn` | Turn detection | ✅ | ✅ | transcribe.cpp |
| `sava` | VAD + turn | ✅ | ✅ | transcribe.cpp |
| `sortformer` | Diarization | ✅ | ✅ | transcribe.cpp |
| `nemotron3_diar` | Streaming diarization | ✅ | ✅ | transcribe.cpp |
| `ecapa_tdnn` | Language ID | ✅ | ✅ | transcribe.cpp |

**Totals:** transcribe.cpp 25 families · transcribe-rs 27 (all 25 + `wav2vec2` + `omniasr`).

## ASR families: feature matrix

Each cell is **C++ / Rust**.

| Family | Max timestamps | Batch fast path | Vocabulary (hotwords / boost) | Prompt / Prefix / Instruct | Translate | PNC / ITN / Style | Diarization | Native stream | LoRA train (Rust) |
|---|---|---|---|---|---|---|---|---|:---:|
| `whisper` | Segment / **Word (DTW) + Token** | ✅ / ✅ | ✅ / ✅ | Prompt ✅/✅, Prefix ✅/✅ | ✅ / ✅ | — | — | — | ✅ |
| `parakeet` | Token / Word + Token | ✅ / **❌** | ⚠️ TDT/RNN-T / ⚠️ TDT/RNN-T | Prompt ⚠️ / ⚠️ | — | not advertised / ⚠️ reported from the GGUF (output as trained, not toggleable) | ✅ multitalker / **❌** | ⚠️ / ⚠️ | ✅ |
| `canary` | — / — | ✅ / ✅ | — | Prefix ⚠️ (canary2) / ⚠️ | ✅ / ✅ | PNC ✅ / ✅ | — | — | ✅ |
| `canary_qwen` | — / — | ✅ / ✅ | ❌ / **✅** | — | — | — | — | — | ✅ |
| `qwen3_asr` | — / — | ✅ / ✅ | ✅ / ✅ | Context prompt ✅ / ✅ | — | — | — | — | ✅ |
| `cohere` | — / — | ✅ / ✅ | — | — | — | PNC (fixed in prompt) / ✅ | — | — | ✅ |
| `cohere_v2` | Word / Word | ✅ / ✅ | — | — | — | Style ✅ / ✅ | — | — | ✅ |
| `granite` | Word ⚠️ / Word ⚠️ | ✅ / ✅ | ⚠️ / ✅ | Prefix ⚠️ (-plus) / **❌**; Instruct ❌ / **✅** | ⚠️ (4.1) / ⚠️ | — | ⚠️ / ⚠️ | — | ✅ |
| `granite_nar` | — / — | ❌ / ❌ | — | — | — | — | — | — | ✅ |
| `granite5_ctc` | — / **Word + Token** | ✅ / **❌** | ❌ / **✅ phrase boost** | — | — | — | — | — | ✅ |
| `moonshine` | — / — | ✅ / ✅ | — | — | — | — | — | — | ✅ |
| `moonshine_streaming` | — / — | ✅ / **❌** | — | — | — | — | — | ✅ / ✅ | ✅ |
| `voxtral` | — / — | ✅ / ✅ | ❌ / **✅** | Instruct ✅ / ✅ | ✅ / ✅ | — | — | — | ✅ |
| `voxtral_realtime` | — / — | ✅ / **❌** | — | — | — | — | — | ✅ / ✅ | ✅ |
| `sensevoice` | — / **Word** | ✅ / **❌** | — | — | — | ITN ✅ / ✅ | — | — | ✅ |
| `funasr_nano` | — / — | ✅ / ✅ | ✅ / ✅ | — | — | ITN ✅ / ✅ | — | — | ✅ |
| `gigaam` | Token / Word + Token | ✅ / **❌** | ❌ / **✅ phrase boost** | — | — | — | — | — | ✅ |
| `medasr` | Token / Word + Token | ✅ / **❌** | ❌ / **✅ phrase boost** | — | — | — | — | — | ✅ |
| `moss` | Segment / Segment | ✅ / ✅ | ⚠️ / ⚠️ | Prompt ✅ / ✅ | — | — | ✅ joint / ✅ joint | — | ✅ |
| `wav2vec2` | n/a / Word + Token | n/a / ❌ | n/a / ✅ phrase boost | — | — | — | — | — | ✅ |
| `omniasr` | n/a / Segment | n/a / ✅ | — | Language prompt (1,600+) | — | — | — | — | ✅ |

Notes:
- **Batch fast path.** C++: the family's `run_batch` hook (batched encoder and/or lockstep decode). Rust: lockstep `Session::run_batch`; families without it still accept `--batch` / `transcribe_run_batch` and run the clips one after another.
- **Language detection** (`supports_language_detect`): Whisper on both sides; the LLM / multilingual families pick the language internally when `-l` is absent.
- **Cancellation** (abort callback) is advertised by every family on both sides.
- Rust-only extras present in every family: LoRA at inference and windowed streaming (see the runtime table).

## Gaps

**transcribe-rs is missing (vs transcribe.cpp):**
1. `parakeet` multitalker diarization (per-speaker runs driven by the embedded diarizer, C++ `run_multitalker`).
2. `granite` transcript prefix (`stt.capability.transcript_prefix`, the *-plus* checkpoints' `prefix_text`).
3. Batched encoder for the encoder-only / streaming families: `parakeet`, `gigaam`, `medasr`, `sensevoice`, `granite5_ctc`, `moonshine_streaming`, `voxtral_realtime` (throughput only; results are the same).
4. CUDA / ROCm backends and the shipped language bindings (Python, Swift, TypeScript).

**transcribe.cpp is missing (vs transcribe-rs):** `wav2vec2` and `omniasr` families; Whisper word/token timestamps; word timestamps for `granite5_ctc` and `sensevoice`; phrase boost on the CTC families; vocabulary in `canary_qwen` and `voxtral`; granite instruct; temperature sampling outside Whisper; opt-in speculative decoding on the Qwen3 decoder; windowed streaming for non-streaming families; LoRA (inference and training).
