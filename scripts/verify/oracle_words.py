"""oracle_words.py MODEL_DIR OUT.json LANG CLIP...: HF word timestamps (CohereAsrV2)."""
import json
import sys

import soundfile as sf
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

model_dir, out_path, lang, *clips = sys.argv[1:]
torch.set_num_threads(16)
proc = AutoProcessor.from_pretrained(model_dir)
model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
res = {}
for c in clips:
    a, _ = sf.read(c, dtype="float32")
    inputs = proc.apply_transcription_request([a], sampling_rate=16000, language=lang)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=400, return_alignment_logits=True)
    texts = proc.decode(out.sequences, skip_special_tokens=True)
    ts = proc.align_word_timestamps(texts, out.alignment_logits, inputs["attention_mask"], language=lang)
    words = [(w["text"], w["timestamp"][0], w["timestamp"][1]) for w in ts[0]["chunks"]]
    res[c.rsplit("/", 1)[-1][:-4]] = words
    print(c, len(words), ts[0].get("alignment_error"), flush=True)
json.dump(res, open(out_path, "w"), ensure_ascii=False)
