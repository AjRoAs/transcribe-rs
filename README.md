# transcribe-rs

<img src="assets/logo.svg" alt="transcribe logo: a shield with tongs lowering a red-hot microphone onto the anvil" width="420">

Pure-Rust speech engine inspired by [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp): GGUF speech-to-text, VAD, diarization, language ID, and turn detection on CPU and GPU (Vulkan / Metal) over [forja-rs](https://github.com/AjRoAs/forja-rs), our pure-Rust tensor library.

## Workspace

- `crates/transcribe-core` — tensors (`tensor`: typed rank and backend, lazy views, over forja), GGUF reader & dequantizer (F32/F16/BF16, Q4–Q6_K), audio decoding (`symphonia`), mel/Kaldi frontends, tokenizers, CPU/GPU backend selection, `Session` / `StreamSession` traits.
- `crates/transcribe-models` — All 25 model families plus `wav2vec2` (Hugging Face `Wav2Vec2ForCTC`; convert with `scripts/convert-wav2vec2.py`) and `omniasr` (Meta omniASR-LLM; `scripts/convert-omniasr.py`) and `tinyasr` (Telegram TinyASR, Zipformer2 packs in audio.cpp's GGUF format): (`whisper`, `parakeet`, `moonshine`, `moonshine_streaming`, `voxtral`, `voxtral_realtime`, `canary`, `canary_qwen`, `qwen3_asr`, `cohere`, `cohere_v2`, `granite`, `granite_nar`, `granite5_ctc`, `sensevoice`, `funasr_nano`, `gigaam`, `medasr`, `sava`, `sortformer`, `moss`, `nemotron3_diar`, `ecapa_tdnn`, `silero_vad`, `smart_turn`). See [docs/ASR-FAMILIES.md](docs/ASR-FAMILIES.md) for the full capability matrix, [docs/COMPARISON.md](docs/COMPARISON.md) for the side-by-side state vs transcribe.cpp, and [docs/TECHNICAL-DEBT.md](docs/TECHNICAL-DEBT.md) for tracked implementation gaps.
- `crates/transcribe-cli` — `transcribe` binary (`asr`, `stream`, `vad`, `diarize`, `langid`, `turn`, `devices`).
- `crates/transcribe-tools` — `transcribe-bench`, `transcribe-quantize` (reference per-tensor policy), `transcribe-import` (Whisper folders from Hugging Face to GGUF) and `transcribe-lora` (create, inspect, convert, merge, train adapters).

## Build & Test

```bash
cargo test --workspace
cargo build --release
cargo build --profile quick   # while developing: near release speed, rebuilds in seconds
```

`forja-rs` is a path dependency: clone it next to this repository. The last version on Burn is the branch `archivo/burn`; [docs/BURN-VS-FORJA.md](docs/BURN-VS-FORJA.md) compares both.

## Usage

```bash
# List CPU/GPU devices
./target/release/transcribe devices

# Pick one by its index in that list (0 = CPU) or its forja id (cpu, gpu:0); TRANSCRIBE_GPU_DEVICE sets the default GPU
./target/release/transcribe --device 1 -m models/whisper-tiny-F16.gguf audio.wav

# ASR (default subcommand)
./target/release/transcribe -m models/whisper-tiny-F16.gguf --gpu -l en audio.wav
./target/release/transcribe -m models/parakeet-tdt_ctc-110m-F16.gguf --cpu audio.wav

# VAD / Diarization / Language ID / Turn detection
./target/release/transcribe vad -m models/silero-vad-v6.2-F32.gguf --cpu audio.wav
./target/release/transcribe diarize -m models/sortformer-q8_0.gguf --cpu audio.wav
./target/release/transcribe langid -m models/lang-id-voxlingua107-ecapa-Q8_0.gguf --cpu --top 5 audio.wav
./target/release/transcribe turn -m models/smart-turn-v3.2-F16.gguf --cpu audio.wav
```


## From another program

`transcribe serve [--device ID]` keeps the model loaded between jobs. It reads one JSON job per line on stdin and writes only JSON on stdout, one event per line; it ends when stdin does. Logs go to stderr.

```
← {"event": "ready", "device": "cpu"}
→ {"id": 1, "model": "/models/whisper-tiny-F16.gguf", "audio": "/tmp/a.wav", "language": "es"}
← {"id": 1, "event": "loading", "part": "whisper-tiny-F16"}
← {"id": 1, "event": "done", "result": {"text": "…", "language": "es", "segments": [{"start": 0.0, "end": 2.1, "text": "…"}]}, "seconds": 0.8}
← {"event": "memory", "devices": [{"id": "cpu", …}]}
```

`task` is `asr` (default), `diarize`, `langid` or `vad`; the result carries what the task gives, with times in seconds. A job that fails writes an `error` event with its `message`, and the next one goes on. `transcribe list [DIR…]` writes the models in those folders (default `~/llms/models/transcribe-rs`) and the fields each one takes, from their GGUF metadata.

## wav2vec2 / CTC checkpoints

```bash
python scripts/convert-wav2vec2.py path/to/hf-checkpoint-dir models/wav2vec2-base-960h-F16.gguf --f16
./target/release/transcribe -m models/wav2vec2-base-960h-F16.gguf --gpu audio.wav
```

Both layouts are covered and match PyTorch (`transformers`) on the tested clips: `facebook/wav2vec2-base-960h` (group-norm front end, post-LN) and `facebook/wav2vec2-large-960h-lv60-self` (layer-norm front end, pre-LN).

**Meta omniASR** (1,600+ languages), every size from the official `transformers` checkpoints (`hf-audio/omniasr-{ctc,llm}-{300m,1b,3b,7b}-v2`):

```bash
python scripts/convert-omniasr.py path/to/omniasr-llm-300m-v2 models/omniASR-LLM-300M-v2-F16.gguf --f16
./target/release/transcribe asr -m models/omniASR-LLM-300M-v2-F16.gguf -l es audio.wav   # -l: ISO 639-1 (es) or omniASR code (spa_Latn); none = auto
```

- **CTC** (`omniasr-ctc-*`) converts to the `wav2vec2` family; so do the community `Wav2Vec2ForCTC` conversions (`aadel4/omniASR-CTC-*`, via `convert-wav2vec2.py`, which reads the space word delimiter from `tokenizer_config.json`). 300M-v2 matches `transformers` EXACT on 11 clips in 10 languages (`scripts/verify/oracle.py w2v`).
- **LLM** (`omniasr-llm-*`) is the `omniasr` family: the same wav2vec2 encoder, a linear projector and a Llama decoder (the shared `Qwen3Decoder`), prompted `[audio] <extra_id_0> <|lang:xxx|> <s>`; per-character output, 30 s chunks decoded in lockstep, `--batch`, `--temperature`, LoRA training. `omniASR-LLM-300M-v2` matches `transformers` EXACT on the same 11 clips in 10 languages, language-agnostic prompt (`scripts/verify/oracle.py omni`).
- Audio is processed in 30 s chunks. The converters need `numpy safetensors gguf` (and `torch` for `.bin` checkpoints).

## Newer open ASR models (Open ASR Leaderboard)

Both run on existing families; only the checkpoint conversion is new. Checked against `transformers` (fp32, greedy) on CPU.

| Model | Family | Convert | Status |
|---|---|---|---|
| `CohereLabs/cohere-transcribe-2.0` (2B) and `-nano` | `cohere_v2` | `python scripts/convert-cohere_v2-hf.py MODEL_DIR out.gguf --variant cohere-transcribe-2.0` (self-contained; reads `alignment_tokenizer/` and `model.safetensors`) | text identical to `transformers` on en/es/de/zh/ar/ja clips |
| `qvac/TranscribePsy2-0.6B` (Parakeet-TDT-0.6B-v3 fine-tune, `.nemo`) | `parakeet` | `python scripts/convert-nemo.py MODEL.nemo out.gguf --name TranscribePsy2-0.6B [--clean-mode]` (self-contained, no NeMo needed; reads the archive with `torch.load(weights_only=True)`) | text and punctuation identical to `transformers`' `ParakeetForTDT` (built from the `.nemo` weights, NeMo's greedy TDT loop) on 4 clips (en, es, de) |
| `SperoAI/odesa-1-mini`, `oruk/orukqwen-asr-1.7b`, `Qwen/Qwen3-ASR-1.7B-hf` (and other Qwen3-ASR fine-tunes; `Musci-research/Musci-ASR-qwen-1019-hf` checked too) | `qwen3_asr` | `python scripts/convert-qwen3_asr.py MODEL_DIR out.gguf` (original `thinker.*` and transformers-native `model.*` layouts) | the four tested ones: text and punctuation identical to `transformers` (en/es, up to 35 s). Converting `Qwen/Qwen3-ASR-0.6B` reproduces the reference GGUF tensor for tensor |

Fine-tunes that only need converting (checked 2026-12-30 on CPU with one Spanish sentence and one synthetic radiology report, no parity run):

| Model | Family | Convert |
|---|---|---|
| Whisper fine-tunes in `transformers` format, bitsandbytes 8-bit included (`yaracostas/DOSPI-Whisper-Medium-Mixed`, `Jbautistas/whisper-large-v3-lora-medical-TTS-aug`) | `whisper` | `transcribe-import MODEL_DIR out.gguf --name NAME` (no Python; weights in one file or several, Q8_0 or `--f16`) |
| `qvac/TranscribePsy2-250M-EU-sub` | `parakeet` | `python scripts/convert-nemo.py MODEL.nemo out.gguf --languages en,es,de,fr,it,nl,pl,pt` |
| `nvidia/stt_es_fastconformer_hybrid_large_pc` (its RNN-T head) | `parakeet` | `python scripts/convert-nemo.py MODEL.nemo out.gguf --languages es` |

`--words` prints one `[start → end] word` line per word (stderr) for models that time words; Cohere Transcribe 2 matches the Hugging Face aligner (`align_word_timestamps`) on en, es and zh clips (word text identical, times within 10 ms). The converter stores the head's own alignment tokenizer (`stt.cohere_v2.ctc.align.*`); GGUFs without it (the reference's published Nano) fall back to mapping main-tokenizer pieces, which fails on some CJK words: reconvert the checkpoint. Word times match `transformers` exactly for the 2B on en/es/de/zh/ja/ar and for Nano on en/es/de/ja/ar; Nano on the zh clip differs on its last word only (the clip ends in near-digital silence, where the alignment head's logits reach -1e4 and the Viterbi path is ill-conditioned).

`qwen3_asr` attends in windows of `n_window_infer` mel frames (8 s) when the GGUF says `stt.qwen3_asr.encoder.windowed_attention` (the converter writes it; `--full-attention` writes whole-clip attention, which is what transcribe.cpp does). Clips under 8 s are identical either way; on longer ones whole-clip attention flips near-tied punctuation relative to `transformers`/vLLM. Override at run time with `TRANSCRIBE_QWEN3_WINDOWED=0|1`. The decode budget grows with the audio (12 tokens/s), so long clips are no longer cut at 448 tokens, and the conv stem runs 16 chunks at a time (a 233 s clip needs ~10 GB, it used to be OOM-killed). On CPU the Qwen3 decoder now runs on host slices with a KV cache grown in place (no per-token concatenation or per-head repeat): the same 233 s clip decodes in 156 s instead of 608 s, with identical text.

## Batching, KV precision, C API

- `transcribe asr --batch N` / `Session::run_batch`: the autoregressive families (Qwen3-ASR, FunASR-nano, canary-qwen, MOSS, Granite, Voxtral, Whisper, Canary, Cohere, Cohere v2, Moonshine) decode the clips in lockstep, so a step for N clips reads the weights once (4 clips: ~1.5-2x less decode time); the rest run one by one.
- `--temperature T` samples every autoregressive decoder (seeded, deterministic; 0 = greedy). `--tokens` prints per-token rows where the family has frame timing; `Transcript::raw_text` keeps the text before special-tag cleanup.
- `--kv-type auto|f32|f16`: decoder KV cache precision; `auto` is f16 for quantized weights (transcribe.cpp's rule).
- `crates/transcribe-capi` builds `libtranscribe.{so,a}`, a drop-in for transcribe.cpp's C API: all 171 functions declared in `include/transcribe.h` and `include/transcribe/*.h` link (devices and backend mask, open/close, run, run_batch, segments/words/tokens/speaker segments, raw text, streaming, abort, logging, timings, capabilities, limits, tokenize, family extensions for whisper/parakeet/voxtral_realtime/moonshine_streaming/sortformer/nemotron3_diar, and the VAD / diarize / langid / turn roles). `crates/transcribe-capi/tests/c/smoke.c` is a C client that exercises it end to end:
  ```bash
  cargo build --release -p transcribe-capi
  gcc -Icrates/transcribe-capi/include crates/transcribe-capi/tests/c/smoke.c -Ltarget/release -ltranscribe -lm -o smoke
  LD_LIBRARY_PATH=target/release ./smoke models/whisper-tiny-F16.gguf audio.wav
  ```
  Static build: backends are compiled in, so `transcribe_init_backends*` only fix the allowed mask. `transcribe_session_get_limits` reports the decoder context (`effective_n_ctx`) but not `max_audio_ms` / `max_kv_bytes` (0).

## Quantize

```bash
./target/release/transcribe-quantize models/whisper-tiny-F16.gguf -t q4_k_m -o whisper-tiny-q4km.gguf
```

Presets: `f16 q4_0 q4_1 q5_0 q5_1 q8_0 q6_k q5_k_m q4_k_m`. Each tensor's role (linear, embedding, conv, norm...) picks its type as in transcribe.cpp's policy, so the output also loads there; K-quants fall back to Q8_0 when a row does not fit a 256 block.

Measured on CPU against the `transformers` fp32 oracles (`scripts/verify/cmp.py`):

| Model | Ref | Q8_0 | Q5_K_M | Q4_K_M |
|---|---|---|---|---|
| `cohere-transcribe-2.0` (2B) | 4.1 GB BF16 | 2.2 GB — exact (4/4: en/es/de/zh) | 1.6 GB — exact (4/4) | 1.4 GB — exact (4/4; `--words` ≤10 ms on en/es) |
| `cohere-transcribe-2.0-nano` | 899 MB BF16 | 504 MB — exact en/es/de, 0 WER zh | 369 MB — exact en/es/de, 0 WER zh | 320 MB — exact en/es/de, 1 punct diff zh |
| `TranscribePsy2-0.6B` | 2.4 GB F32 (1.2 GB F16: exact) | 706 MB — exact (4/4: en/es/de/dots) | 524 MB — exact (4/4) | 463 MB — exact (4/4) |
| `odesa-1-mini` (1.7B) | 3.9 GB F16 | 2.1 GB — exact (3/3: jfk/es/dots) | 1.5 GB — 0 WER (3/3) | 1.3 GB — en 0 WER; empty on `fleurs-es` and `dots`, same as transcribe.cpp |

## Performance

CPU: `gemm` crate matmul, host linears with Rayon and AVX2 / AVX-512 VNNI integer kernels for every quant type the presets emit (`Q4_0/1`, `Q5_0/1`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`; F16 kept as is), GGUF pages released once a tensor is converted, fused attention, decoders on the host. GPU (Vulkan / Metal): custom WGSL products with the bias in the same pass (`gpu.rs`, packed-F16 `FastLinear::DeviceF16` enabled by default; `TRANSCRIBE_GPU_F16=0` to disable), fused attention kernel, conv rewrites, decoders on the host. Both match transcribe.cpp's text on the tested clips. Numbers vary with the machine; measure with `transcribe-bench`. A/B switches and internals: `CONTEXT-PARAFAMIGLIAS.md`.

Decoder steps over `Q4_K` weights run on forja's threads, one per physical core (CPUs with AVX-512 VNNI). `TRANSCRIBE_STEP_THREADS=N` limits them, for machines where memory is the bottleneck.

NPU (AMD XDNA 2, x86-64 Linux; untested on the hardware): `TRANSCRIBE_NPU=1` with `--cpu` sends the large matrix products to it, in practice the feed-forward layers of encoders over many frames (Whisper, or clips of 30 s and more), and the CPU does the rest. Those weights are rounded to bf16 and kept twice in memory. To check the results and compare times with the CPU: `cargo test --release -p transcribe-models npu -- --ignored --nocapture`.

### CPU benchmark: `transcribe-rs` vs `transcribe.cpp` (`jfk.wav`, 11.0 s, 20-thread Ryzen)

Measured with `transcribe-bench --only cpu` (Rust) vs Release `transcribe-bench --backend cpu` (C++, ggml), warmup=1, runs=2 (1 for >1.8 GB). `Rust/C++ < 1.0x` means Rust is faster.

| Model | Arch | Size | Rust | C++ | Rust/C++ | Rust RTFx | Rust RSS | C++ RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `moonshine-tiny-F16` | `moonshine` | 56 MB | 0.12 s | 0.11 s | 1.09x | 90.9x | 194 MB | 151 MB |
| `moonshine-streaming-tiny-F16` | `moonshine_streaming` | 86 MB | 0.12 s | 0.09 s | 1.34x | 90.9x | 230 MB | 229 MB |
| `parakeet-tdt_ctc-110m-F16` | `parakeet` | 219 MB | 0.22 s | 0.11 s | 1.98x | 50.0x | 605 MB | 413 MB |
| `whisper-tiny-F16` | `whisper` | 76 MB | 0.24 s | 0.22 s | 1.11x | 45.5x | 293 MB | 186 MB |
| `sava-F32` | `sava` | 98 MB | 0.24 s | n/a | — | 45.5x | 157 MB | — |
| `medasr-F32` | `medasr` | 402 MB | 0.26 s | 0.20 s | 1.34x | 41.7x | 535 MB | 482 MB |
| `SenseVoiceSmall-F32` | `sensevoice` | 893 MB | 0.33 s | 0.34 s | **0.96x** | 33.3x | 1.0 GB | 1009 MB |
| `canary-180m-flash-F16` | `canary` | 364 MB | 0.47 s | 0.30 s | 1.59x | 23.3x | 812 MB | 645 MB |
| `cohere-transcribe-2.0-nano` (`Q4_K_M`) | `cohere_v2` | 320 MB | 0.47 s | 0.25 s | 1.92x | 23.3x | 786 MB | 488 MB |
| `gigaam-v4-e2e-rnnt-Q4_K_M` | `gigaam` | 137 MB | 0.52 s | 0.20 s | 2.60x | 21.3x | 1.0 GB | 246 MB |
| `wav2vec2-base-960h-F16` | `wav2vec2` | 180 MB | 0.52 s | not in C++ | — | 21.3x | 404 MB | — |
| `granite-speech-5.0-470m-turboctc-F16` | `granite5_ctc` | 904 MB | 0.54 s | 0.35 s | 1.53x | 20.4x | 2.0 GB | 1009 MB |
| `gigaam-F16` | `gigaam` | 457 MB | 0.54 s | 0.26 s | 2.07x | 20.4x | 1.0 GB | 568 MB |
| `cohere-transcribe-2.0-nano` (`BF16`) | `cohere_v2` | 899 MB | 0.65 s | 0.71 s | **0.91x** | 16.9x | 1.1 GB | 2.8 GB |
| `TranscribePsy2-0.6B` (`F16`) | `parakeet` | 1.2 GB | 0.73 s | 0.44 s | 1.67x | 15.2x | 2.7 GB | 1.7 GB |
| `TranscribePsy2-0.6B` (`Q4_K_M`) | `parakeet` | 463 MB | 0.73 s | 0.36 s | 2.01x | 15.2x | 2.7 GB | 962 MB |
| `TranscribePsy2-0.6B` (`F32`) | `parakeet` | 2.3 GB | 0.75 s | 0.55 s | 1.35x | 14.7x | 2.7 GB | 2.5 GB |
| `cohere-transcribe-2.0` (`Q4_K_M`) | `cohere_v2` | 1.3 GB | 0.99 s | 0.62 s | 1.59x | 11.1x | 3.0 GB | 1.5 GB |
| `wav2vec2-large-960h-lv60-self-F16` | `wav2vec2` | 602 MB | 1.13 s | not in C++ | — | 9.7x | 881 MB | — |
| `cohere-transcribe-2.0` (`BF16`) | `cohere_v2` | 4.0 GB | 1.71 s | 1.92 s | **0.89x** | 6.5x | 4.3 GB | 11.8 GB |
| `funasr-nano-BF16` | `funasr_nano` | 1.6 GB | 1.80 s | 1.06 s | 1.71x | 6.1x | 2.2 GB | 1.9 GB |
| `Qwen3-ASR-0.6B-F16` | `qwen3_asr` | 1.5 GB | 1.98 s | 1.56 s | 1.27x | 5.6x | 1.8 GB | 2.0 GB |
| `odesa-1-mini` (`Q5_K_M`) | `qwen3_asr` | 1.4 GB | 1.98 s | 1.36 s | 1.45x | 5.6x | 2.5 GB | 1.9 GB |
| `odesa-1-mini` (`Q8_0`) | `qwen3_asr` | 2.0 GB | 2.41 s | 2.23 s | 1.08x | 4.6x | 2.4 GB | 2.6 GB |
| `odesa-1-mini` (`F16`) | `qwen3_asr` | 3.8 GB | 4.52 s | 3.56 s | 1.27x | 2.4x | 4.1 GB | 4.3 GB |
| `musci-asr-1.7b` (`F16`) | `qwen3_asr` | 3.8 GB | 4.60 s | 3.91 s | 1.18x | 2.4x | 4.1 GB | 4.3 GB |
| `voxtral-q4` | `voxtral` | 2.8 GB | 5.91 s | 6.02 s | **0.98x** | 1.9x | 4.9 GB | 3.1 GB |

Non-ASR (`transcribe <subcmd> --cpu` vs `transcribe-cli --backend cpu`, wall time including model load on `jfk.wav`):

| Model | Task | Size | Rust wall | C++ wall | Rust/C++ | Rust RSS | C++ RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| `silero-vad-v6.2-F32` | `vad` | 1.2 MB | 0.05 s | 0.06 s | **0.75x** | 57 MB | 68 MB |
| `smart-turn-v3.2-F16` | `turn` | 16.7 MB | 0.07 s | 0.08 s | **0.89x** | 127 MB | 88 MB |
| `lang-id-voxlingua107-ecapa-Q8_0` | `langid` | 25.5 MB | 0.24 s | 0.21 s | 1.17x | 241 MB | 164 MB |
| `sortformer-q8_0` | `diarize` | 133 MB | 0.54 s | 0.30 s | 1.80x | 603 MB | 273 MB |
| `sortformer-f16` | `diarize` | 226 MB | 0.73 s | 0.48 s | 1.51x | 601 MB | 365 MB |

Notes:
- Rust beats C++ on `cohere-transcribe-2.0` (`BF16`, 0.89x time / 4.3 GB vs 11.8 GB RSS), `cohere-transcribe-2.0-nano` (`BF16`, 0.91x / 1.1 GB vs 2.8 GB), `SenseVoiceSmall` (0.96x), `voxtral-q4` (0.98x), `silero-vad` and `smart-turn`, and stays within 1.08x–1.35x on `odesa-1-mini` (`Q8_0`/`F16`), `musci-asr-1.7b`, `Qwen3-ASR-0.6B`, `whisper-tiny`, `moonshine` and `TranscribePsy2-0.6B` (`F32`). RSS is now at or below C++ on the `qwen3_asr` family (`Q8_0` 2.4 vs 2.6 GB, `F16` 4.1 vs 4.3 GB).
- Quantized models run on native integer kernels (`Q5_K`/`Q6_K`/`Q8_0` used to be widened to F16 at load): `odesa-1-mini` `Q5_K_M` went from 4.41 s / 6.1 GB to 1.98 s / 2.5 GB, `Q8_0` from 4.18 s / 6.6 GB to 2.41 s / 2.4 GB, `voxtral-q4` from 6.43 s / 7.8 GB to 5.91 s / 4.9 GB. Activation sums for the block offsets follow ggml's `bsums`, so outputs match transcribe.cpp more closely than the old widened path (e.g. `odesa-1-mini` `Q4_K_M`). `TRANSCRIBE_QUANT_EXACT=1` restores the exact f32 path.
- The largest remaining gaps (`gigaam`, `parakeet`/`TranscribePsy2`, `canary`, `sortformer`) are conformer encoders.

### GPU benchmark (`wgpu` / Vulkan vs `transcribe.cpp`)

Pending measurement on Radeon 880M (Vulkan): the host `amdgpu` device (`/dev/dri/renderD128`) is currently wedged (`VK_ERROR_INCOMPATIBLE_DRIVER` / `Cannot allocate memory`) and requires a reboot before populating the GPU table with `transcribe-bench --only gpu` vs `transcribe-bench --backend vulkan`.

## Streaming and interim results

```bash
# Committed text on stdout as it settles, the interim tail on stderr (dimmed on a terminal)
./target/release/transcribe stream -m models/whisper-tiny-F16.gguf --cpu -l en audio.wav
# One JSON object per update: {"t","committed","tentative","segment_end","final"}
./target/release/transcribe stream --json -m models/parakeet-tdt_ctc-110m-F16.gguf --cpu audio.wav
# Live: raw 16 kHz mono s16le PCM on stdin
arecord -q -f S16_LE -r 16000 -c 1 -t raw | ./target/release/transcribe stream -m MODEL.gguf -
```

Models that stream natively (`moonshine_streaming`, `voxtral_realtime`, cache-aware `parakeet`) are fed directly. Every other model streams through a window that is re-decoded every `--step` seconds (default 1): words two consecutive decodes agree on are committed (LocalAgreement-2), a pause of `--silence` seconds commits the rest, and the window is cut at its quietest point after `--window` seconds. `--windowed` forces this mode. Library: `transcribe_core::stream::Streamer`.

## Vocabulary, prompts, prefixes, instructions

| Flag | whisper | parakeet (TDT/RNN-T) | qwen3_asr | granite | funasr_nano | canary (v2) | voxtral (2507) |
|---|---|---|---|---|---|---|---|
| `--vocabulary a,b,c` / `--vocabulary-file F` | yes | yes (phrase boosting) | yes | yes | yes | | |
| `--prompt TEXT` | yes | | yes | | | | instruction |
| `--prefix TEXT` | yes | | | | | yes | |
| `--task instruct --prompt "..."` | | | | | | | yes |

A request the model cannot honor is an error where it would change the meaning of the run (`--prefix`, `--task instruct`) and a warning where it is only a hint (`--vocabulary`, `--prompt`). Over the prompt budget, the context is trimmed first and then terms are dropped from the end of the list. Long-form whisper conditions each window on the previous text only with `--condition-on-prev`.

## LoRA

```bash
# Use an adapter (GGUF, or PEFT adapter_model.safetensors for whisper); PATH[:STRENGTH], repeatable
./target/release/transcribe -m models/whisper-tiny-F16.gguf --lora my-adapter.gguf:0.8 audio.wav

# Fine-tune: manifest lines are `audio<TAB>text[<TAB>language]` or JSONL
./target/release/transcribe-lora train -m models/whisper-tiny-F16.gguf --data train.tsv -o my-adapter.gguf --rank 8 --epochs 3
# Check the targets first: teacher forcing the model's own transcripts must match its greedy output
TRANSCRIBE_LORA_CHECK=1 ./target/release/transcribe-lora train -m MODEL.gguf --data own.tsv --epochs 1 --lr 1e-9 -o check.gguf
./target/release/transcribe-lora info my-adapter.gguf
./target/release/transcribe-lora merge -m MODEL.gguf --lora my-adapter.gguf -o merged.gguf   # --quantize keep|f32|f16|q8_0|...
./target/release/transcribe-lora extract --base base.gguf --tuned finetuned.gguf --rank 16 -o delta.gguf
./target/release/transcribe-lora convert adapter_model.safetensors --arch whisper -o adapter.gguf
./target/release/transcribe-lora new -m MODEL.gguf --rank 8 -o fresh.gguf
```

Adapters use the llama.cpp layout (`<tensor>.lora_a`, `<tensor>.lora_b`, `adapter.lora.alpha`) and load on every family and backend. F32 targets are merged (`W + strength * alpha/rank * B A`); quantized and half targets keep their storage and integer kernels and run the low-rank branch next to them (QLoRA-style), so an adapter never widens Q8/Q4/F16 weights. `transcribe-lora merge` re-quantizes merged tensors to their original type by default.

Training runs on the CPU autodiff backend with Adam, on the linears selected by `--targets` (default: the attention query/value projections, `attn[._](linear_)?(q|v|qkv|kv|qk_in|vg_in)\.weight$`); quantized bases stay quantized. The loss follows each family's decoding:

| Loss | Families |
|---|---|
| Teacher-forced cross-entropy (decoder) | `whisper`, `qwen3_asr`, `funasr_nano`, `canary_qwen`, `moss`, `granite`, `voxtral`, `canary`, `cohere_asr`, `cohere_v2`, `moonshine`, `moonshine_streaming` |
| Frame-aligned cross-entropy (one token per audio frame: `[STREAMING_WORD]` + word tokens where a word starts, `[STREAMING_PAD]` elsewhere; word starts spread over the voiced span by character offset) | `voxtral_realtime` |
| CTC | `wav2vec2`, `medasr`, `sensevoice`, `granite_speech5_ctc`, `granite_speech_nar` (over the editor, EOS as blank), `parakeet`/`gigaam` CTC heads |
| Transducer (TDT / RNN-T), host decoder frozen, encoder trained | `parakeet`, `gigaam` |

Not trainable: the VAD / turn / language-ID / diarization models (they need frame or speaker labels, or have no `FastLinear` layers); adapters still load on all of them.
