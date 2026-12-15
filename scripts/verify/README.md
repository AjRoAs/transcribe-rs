# Parity checks against `transformers`

Used to verify the checkpoints listed in the top-level README. Python env: `torch transformers soundfile sentencepiece pyyaml` (+ `torchaudio` for word timestamps).

| Script | What it does |
|---|---|
| `oracle.py {cohere2\|odesa\|w2v\|omni} MODEL_DIR OUT.json CLIP...` | greedy fp32 transcripts from `transformers` (`w2v`: Wav2Vec2ForCTC, incl. omniASR CTC; `omni`: hf-audio/omniasr-llm-*, `LANG_CODE=spa_Latn` forces a language) (`ATTN=eager` to force the eager attention path) |
| `oracle_parakeet.py MODEL.nemo OUT.json CLIP...` | Parakeet-TDT transcripts: builds `ParakeetForTDT` from the `.nemo` weights and runs NeMo's greedy TDT loop by hand |
| `oracle_words.py MODEL_DIR OUT.json LANG CLIP...` | Cohere Transcribe 2 word times (`align_word_timestamps`) |
| `cmp.py BIN GGUF ORACLE.json CLIP... [-- extra args]` | runs `transcribe asr` per clip; prints EXACT (same text and punctuation), MATCH (same words) or DIFF |
| `cmp_words.py BIN GGUF ORACLE.json CLIP NSEG [LANG]` | compares word text and times (tolerance 10 ms) |

Compare on EXACT, not MATCH: a punctuation flip is the first sign of a real difference.
