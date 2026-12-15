"""Reference transcripts from Hugging Face transformers: oracle.py {cohere2|odesa|w2v|omni} MODEL_DIR OUT.json CLIP...
Greedy decode, float32, CPU. `w2v` = any Wav2Vec2ForCTC checkpoint (wav2vec2, omniASR CTC from aadel4/*);
`omni` = hf-audio/omniasr-llm-* (language-agnostic prompt; LANG=xxx_Xxxx forces one)."""
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch

kind, model_dir, out_path, *clips = sys.argv[1:]
torch.set_num_threads(16)
res = {}


def load(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    assert sr == 16000, (path, sr)
    return a


if kind == "cohere2":
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(model_dir)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
    lang_for = {"fleurs-es": "es", "fleurs-de": "de", "german": "de", "fleurs-fr": "fr", "fleurs-ja": "ja",
                "ja-long": "ja", "ja-short": "ja", "fleurs-zh": "zh", "ar-short": "ar", "ar-long": "ar",
                "ko-short": "ko", "ko-long": "ko", "fleurs-ru": None}
    for c in clips:
        name = c.rsplit("/", 1)[-1][:-4]
        lang = lang_for.get(name, "en")
        t = time.time()
        kw = {"language": lang} if lang else {}
        inputs = proc.apply_transcription_request([load(c)], sampling_rate=16000, **kw)
        inputs = inputs.to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=400)
        text = proc.decode(out, skip_special_tokens=True)
        text = text[0] if isinstance(text, list) else text
        res[name] = text
        print(name, lang, f"{time.time() - t:.1f}s", text, flush=True)
elif kind == "w2v":
    from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    tok = Wav2Vec2CTCTokenizer.from_pretrained(model_dir)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, dtype=torch.float32).eval()
    for c in clips:
        name = c.rsplit("/", 1)[-1][:-4]
        t = time.time()
        x = fe(load(c), sampling_rate=16000, return_tensors="pt").input_values
        with torch.no_grad():
            ids = model(x).logits[0].argmax(-1).tolist()
        text = tok.decode(ids)
        res[name] = text
        print(name, f"{time.time() - t:.1f}s", repr(text), flush=True)
elif kind == "omni":
    import os
    from transformers import AutoProcessor, OmniASRForConditionalGeneration

    proc = AutoProcessor.from_pretrained(model_dir)
    model = OmniASRForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
    for c in clips:
        name = c.rsplit("/", 1)[-1][:-4]
        t = time.time()
        inputs = proc.apply_transcription_request(load(c), language=os.environ.get("LANG_CODE"))
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1000, do_sample=False)
        text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        res[name] = text
        print(name, f"{time.time() - t:.1f}s", repr(text), flush=True)
else:
    from transformers import AutoProcessor, AutoModelForMultimodalLM

    proc = AutoProcessor.from_pretrained(model_dir)
    import os
    model = AutoModelForMultimodalLM.from_pretrained(model_dir, dtype=torch.float32, **({"attn_implementation": os.environ["ATTN"]} if os.environ.get("ATTN") else {})).eval()
    for c in clips:
        name = c.rsplit("/", 1)[-1][:-4]
        t = time.time()
        inputs = proc.apply_transcription_request(audio=load(c), sampling_rate=16000) if hasattr(proc, "apply_transcription_request") else None
        inputs = inputs.to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
        text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        res[name] = text
        print(name, f"{time.time() - t:.1f}s", repr(text), flush=True)
json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
