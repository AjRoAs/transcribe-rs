# transcribe-rs

Pure-Rust port of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp): GGUF speech-to-text, VAD, diarization, language ID, and turn detection on CPU (`NdArray`) and GPU (`wgpu` — Vulkan / Metal / DX12) using Burn 0.18.

## Workspace

- `crates/transcribe-core` — GGUF reader & dequantizer (F32/F16/BF16, Q4–Q6_K), audio decoding (`symphonia`), mel/Kaldi frontends, tokenizers, CPU/GPU backend selection, `Session` / `StreamSession` traits.
- `crates/transcribe-models` — All 25 model families plus `wav2vec2` (Hugging Face `Wav2Vec2ForCTC`; convert with `scripts/convert-wav2vec2.py`): (`whisper`, `parakeet`, `moonshine`, `moonshine_streaming`, `voxtral`, `voxtral_realtime`, `canary`, `canary_qwen`, `qwen3_asr`, `cohere`, `cohere_v2`, `granite`, `granite_nar`, `granite5_ctc`, `sensevoice`, `funasr_nano`, `gigaam`, `medasr`, `sava`, `sortformer`, `moss`, `nemotron3_diar`, `ecapa_tdnn`, `silero_vad`, `smart_turn`).
- `crates/transcribe-cli` — `transcribe` binary (`asr`, `stream`, `vad`, `diarize`, `langid`, `turn`, `devices`).
- `crates/transcribe-tools` — `transcribe-bench`, `transcribe-quantize` (reference per-tensor policy) and `transcribe-lora` (create, inspect, convert, merge, train adapters).

## Build & Test

```bash
cargo test --workspace
cargo build --release
```

## Usage

```bash
# List CPU/GPU devices
./target/release/transcribe devices

# ASR (default subcommand)
./target/release/transcribe -m models/whisper-tiny-F16.gguf --gpu -l en audio.wav
./target/release/transcribe -m models/parakeet-tdt_ctc-110m-F16.gguf --cpu audio.wav

# VAD / Diarization / Language ID / Turn detection
./target/release/transcribe vad -m models/silero-vad-v6.2-F32.gguf --cpu audio.wav
./target/release/transcribe diarize -m models/sortformer-q8_0.gguf --cpu audio.wav
./target/release/transcribe langid -m models/lang-id-voxlingua107-ecapa-Q8_0.gguf --cpu --top 5 audio.wav
./target/release/transcribe turn -m models/smart-turn-v3.2-F16.gguf --cpu audio.wav
```


## wav2vec2 / CTC checkpoints

```bash
python scripts/convert-wav2vec2.py path/to/hf-checkpoint-dir models/wav2vec2-base-960h-F16.gguf --f16
./target/release/transcribe -m models/wav2vec2-base-960h-F16.gguf --gpu audio.wav
```

Both layouts are covered and match PyTorch (`transformers`) on the tested clips: `facebook/wav2vec2-base-960h` (group-norm front end, post-LN) and `facebook/wav2vec2-large-960h-lv60-self` (layer-norm front end, pre-LN). Audio is processed in 30 s chunks. The converter folds the weight-normalized positional conv; it needs `numpy safetensors gguf` (and `torch` for `.bin` checkpoints).

## Quantize

```bash
./target/release/transcribe-quantize models/whisper-tiny-F16.gguf -t q4_k_m -o whisper-tiny-q4km.gguf
```

Presets: `f16 q4_0 q4_1 q5_0 q5_1 q8_0 q6_k q5_k_m q4_k_m`. Each tensor's role (linear, embedding, conv, norm...) picks its type as in transcribe.cpp's policy, so the output also loads there; K-quants fall back to Q8_0 when a row does not fit a 256 block.

## Performance

CPU: `gemm` crate matmul, F16/Q4 host linears with Rayon and AVX2 / AVX-512 VNNI integer kernels, fused attention, decoders on the host. GPU (wgpu / Vulkan): custom WGSL matmul registered as a fusion op, fused attention kernel, conv rewrites, decoders on the host. Both match transcribe.cpp's text on the tested clips (CPU and GPU). On the dev machine (Ryzen, 20 threads, Radeon 880M) `voxtral-q4` takes about 6 s on 11 s of audio on CPU (C++: 5.2 s) and about 6 s on GPU (C++: 2.6 s); most other models run within 1.2-2x of C++ on GPU and at or near parity on CPU. Numbers vary with the machine; measure with `transcribe-bench`. A/B switches and internals: `CONTEXT-PARAFAMIGLIAS.md`.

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

# Fine-tune (whisper): manifest lines are `audio<TAB>text[<TAB>language]` or JSONL
./target/release/transcribe-lora train -m models/whisper-tiny-F16.gguf --data train.tsv -o my-adapter.gguf --rank 8 --epochs 3
./target/release/transcribe-lora info my-adapter.gguf
./target/release/transcribe-lora merge -m MODEL.gguf --lora my-adapter.gguf -o merged.gguf
./target/release/transcribe-lora extract --base base.gguf --tuned finetuned.gguf --rank 16 -o delta.gguf
./target/release/transcribe-lora convert adapter_model.safetensors --arch whisper -o adapter.gguf
./target/release/transcribe-lora new -m MODEL.gguf --rank 8 -o fresh.gguf
```

Adapters use the llama.cpp layout (`<tensor>.lora_a`, `<tensor>.lora_b`, `adapter.lora.alpha`). Loading merges `W + strength * alpha/rank * B A` into the weights in memory, on any model family and backend, so inference costs nothing extra (quantized targets are widened to F32 for the merge; `transcribe-lora merge` + `transcribe-quantize` bakes it into a new file). Training runs on the CPU autodiff backend, with Adam, on the linears selected by `--targets` (default `attn\.(q|v)\.weight$`); only whisper has a trainable loss so far.
