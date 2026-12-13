# ASR models worth adding

Researched 2026-12-12 from model cards and search results. **Nothing here is implemented or numerically verified**: transcribe.cpp has none of these families, so there is no reference to check parity against. Architecture notes come from the cards and papers, not from reading the checkpoints.

## Already covered (convert the checkpoint, no new code)

| Model | Family here | Note |
|---|---|---|
| Whisper large-v3, large-v3-turbo, distil-large-v3.5 (MIT) | `whisper` | Same graph; needs a converted GGUF with the right hyper-parameters. |
| parakeet-tdt-0.6b-v3, Nemotron speech streaming 0.6B (cache-aware FastConformer) | `parakeet` | Streaming variant takes the native `stream` path. |
| canary-1b-v2 | `canary` | |
| cohere-transcribe-2.0 (full size; nano is tested) | `cohere_v2` | Ranks #4 on the open ASR leaderboard (4.97 WER) at the time of writing. |
| Qwen3-ASR 1.7B (Apache) | `qwen3_asr` | The 0.6B is tested. |
| Granite-Speech 4.1 2B plus | `granite` | |

## Worth a new family, in order

1. **Meta omniASR-CTC (300M-7B, Apache-2.0)**: wav2vec2-style encoder with a CTC head, 1,600+ languages. **The `wav2vec2` family now runs the same graph** (verified against PyTorch on the two Hugging Face layouts). What is missing is a converter for the fairseq2 `.pt` checkpoint (tensor names, and a SentencePiece vocabulary instead of characters); that needs `torch.load` of a pickle and was not done. The LLM variants (omniASR-LLM) add a decoder and are a second step.
2. **FireRedASR2-AED (Apache-2.0, en/zh)**: Conformer encoder + attention decoder, the same building blocks as `canary` and `cohere`. The LLM variant would reuse the `qwen3_asr` / `granite` adapter pattern.
3. **Kyutai STT (stt-2.6b-en, stt-1b-en_fr; CC-BY-4.0)**: streaming by design (delayed streams over the Mimi codec: conv encoder + RVQ + causal Transformer). Best fit for live use, but Mimi alone is a sizeable port and the weights ship for the `moshi` library, so it needs a conversion script too.
4. **Dolphin (Apache-2.0; base/small/medium/large)**: E-Branchformer encoder with CTC + attention decoder, 40 Eastern languages. E-Branchformer (cgMLP branch) is the one block with no equivalent here.
5. **Zipformer transducers (icefall / sherpa)**: `gigaam`'s Zapformer encoder is the same lineage; a streaming Zipformer would mostly be a new loader plus chunked-cache state.
6. **wav2vec2 / MMS CTC**: covered by item 1's work; note MMS weights are CC-BY-NC.

Leaderboard entries that are API-only (yoob, Zoom scribe, ElevenLabs scribe, Otter, Azure, Mistral voxtral-transcribe-3...) have no weights to port. The leaderboard changes weekly; check the open-weights flag before investing.

## How to add one

Write a PyTorch/NeMo reference that dumps per-layer activations for a fixed clip, port layer by layer comparing against those dumps (the way `gigaam` and `voxtral` were brought to parity), then add a converter that writes the GGUF keys the loader reads.
