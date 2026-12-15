# ASR models worth adding

Researched 2026-12-12 from model cards and search results; the "Already covered" rows marked **Verified** were run against `transformers` on 2026-12-13. **The families under "Worth a new family" are not implemented or numerically verified**: transcribe.cpp has none of these families, so there is no reference to check parity against. Architecture notes come from the cards and papers, not from reading the checkpoints.

## Already covered (convert the checkpoint, no new code)

| Model | Family here | Note |
|---|---|---|
| Whisper large-v3, large-v3-turbo, distil-large-v3.5 (MIT) | `whisper` | Same graph; needs a converted GGUF with the right hyper-parameters. |
| parakeet-tdt-0.6b-v3, Nemotron speech streaming 0.6B (cache-aware FastConformer) | `parakeet` | Streaming variant takes the native `stream` path. |
| canary-1b-v2 | `canary` | |
| cohere-transcribe-2.0 (2B) and -nano (Apache) | `cohere_v2` | **Verified** (2026-12-13): text identical to `transformers` on 8 clips (en, es, de, zh, ar, ja). Convert with `scripts/convert-cohere_v2-hf.py`. #4 on the open ASR leaderboard (4.97 WER) when checked. |
| Qwen3-ASR 1.7B (Apache), SperoAI odesa-1-mini, oruk orukqwen-asr-1.7b | `qwen3_asr` | **Verified** (odesa-1-mini, orukqwen-asr-1.7b, Qwen3-ASR-1.7B-hf: byte-identical to `transformers`). Convert with `scripts/convert-qwen3_asr.py`. Musci-ASR-qwen-1019-hf verified the same way. oruk-fourier-2b (CC-BY-NC) shares the layout, untested. |
| TranscribePsy2-0.6B (qvac, Apache; Parakeet-TDT-0.6B-v3 fine-tune, 8202-token vocabulary) | `parakeet` | **Runs** via `scripts/convert-nemo.py` (reads the `.nemo` without NeMo; `--clean-mode` folds the optional clean-mode adapter). Text and punctuation identical to `transformers`' `ParakeetForTDT` on 4 clips (en, es, de). Its own GGUF (for QVAC's engine) was not tried. |
| Granite-Speech 4.1 2B plus | `granite` | |

## Worth a new family, in order

1. **Meta omniASR-CTC (300M-7B, Apache-2.0)**: wav2vec2-style encoder with a CTC head, 1,600+ languages. **Done for the CTC models via `wav2vec2`**: the `Wav2Vec2ForCTC` conversions on Hugging Face (300M, 1B; v1/v2) convert with `scripts/convert-wav2vec2.py` and `omniASR-CTC-300M-v2` matches `transformers` EXACT on 11 clips in 10 languages. Still open: a converter for the raw fairseq2 `.pt` checkpoints (needed for 3B/7B, which have no HF conversion), and the LLM variants (omniASR-LLM: wav2vec2 encoder + LLaMA decoder), a new family.
2. **FireRedASR2-AED (Apache-2.0, en/zh)**: Conformer encoder + attention decoder, the same building blocks as `canary` and `cohere`. The LLM variant would reuse the `qwen3_asr` / `granite` adapter pattern.
3. **Kyutai STT (stt-2.6b-en, stt-1b-en_fr; CC-BY-4.0)**: streaming by design (delayed streams over the Mimi codec: conv encoder + RVQ + causal Transformer). Best fit for live use, but Mimi alone is a sizeable port and the weights ship for the `moshi` library, so it needs a conversion script too.
4. **Dolphin (Apache-2.0; base/small/medium/large)**: E-Branchformer encoder with CTC + attention decoder, 40 Eastern languages. E-Branchformer (cgMLP branch) is the one block with no equivalent here.
5. **Zipformer transducers (icefall / sherpa)**: `gigaam`'s Zapformer encoder is the same lineage; a streaming Zipformer would mostly be a new loader plus chunked-cache state.
6. **wav2vec2 / MMS CTC**: covered by item 1's work; note MMS weights are CC-BY-NC.

Skipped: SperoAI odesa-1-fast (config says `SovereignAITranscribeForConditionalGeneration` with a Whisper-large-v3 audio config and custom code: not Qwen3-ASR, so a new family), TheStageAI thewhisper-large-v3-turbo (the repo lists `.enc` engine files; whether plain weights ship was not checked), ishiki-asr-1.0 (13B ensemble).

Leaderboard entries that are API-only (yoob, Zoom scribe, ElevenLabs scribe, Otter, Azure, Mistral voxtral-transcribe-3...) have no weights to port. The leaderboard changes weekly; check the open-weights flag before investing.

## How to add one

Write a PyTorch/NeMo reference that dumps per-layer activations for a fixed clip, port layer by layer comparing against those dumps (the way `gigaam` and `voxtral` were brought to parity), then add a converter that writes the GGUF keys the loader reads.
