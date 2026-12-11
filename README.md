# transcribe-rs

Pure-Rust port of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp): GGUF speech-to-text, VAD, diarization, language ID, and turn detection on CPU (`NdArray`) and GPU (`wgpu` — Vulkan / Metal / DX12) using Burn 0.18.

## Workspace

- `crates/transcribe-core` — GGUF reader & dequantizer (F32/F16/BF16, Q4–Q6_K), audio decoding (`symphonia`), mel/Kaldi frontends, tokenizers, CPU/GPU backend selection, `Session` / `StreamSession` traits.
- `crates/transcribe-models` — All 25 model families (`whisper`, `parakeet`, `moonshine`, `moonshine_streaming`, `voxtral`, `voxtral_realtime`, `canary`, `canary_qwen`, `qwen3_asr`, `cohere`, `cohere_v2`, `granite`, `granite_nar`, `granite5_ctc`, `sensevoice`, `funasr_nano`, `gigaam`, `medasr`, `sava`, `sortformer`, `moss`, `nemotron3_diar`, `ecapa_tdnn`, `silero_vad`, `smart_turn`).
- `crates/transcribe-cli` — `transcribe` binary (`asr`, `vad`, `diarize`, `langid`, `turn`, `devices`).
- `crates/transcribe-tools` — `transcribe-bench` and `transcribe-quantize`.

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
