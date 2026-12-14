"""oracle_parakeet.py NEMO OUT.json CLIP...: greedy transcripts from transformers' ParakeetForTDT built from a .nemo."""
import io
import json
import re
import sys
import tarfile
import importlib.util

import soundfile as sf
import torch
import yaml
import sentencepiece as spm
from transformers import ParakeetFeatureExtractor, ParakeetForTDT, ParakeetTDTConfig

nemo, out, *clips = sys.argv[1:]
spec = importlib.util.spec_from_file_location("cp", "/tmp/transcribe.cpp/scripts/convert-parakeet.py")
sys.path.insert(0, "/tmp/transcribe.cpp/scripts")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

tf = tarfile.open(nemo)
rd = lambda suf: tf.extractfile([n for n in tf.getnames() if n.endswith(suf)][0]).read()
cfg = yaml.safe_load(rd("model_config.yaml"))
sd = torch.load(io.BytesIO(rd("model_weights.ckpt")), map_location="cpu", weights_only=True)
sd = {k: v for k, v in sd.items() if not k.startswith("clean_mode.")}
sp = spm.SentencePieceProcessor()
sp.LoadFromSerializedProto(rd("_tokenizer.model"))

enc, pre = cfg["encoder"], cfg["preprocessor"]
vocab = cfg["decoder"]["vocab_size"]
config = ParakeetTDTConfig(
    vocab_size=vocab + 1,
    blank_token_id=vocab,
    pad_token_id=vocab,
    decoder_hidden_size=cfg["model_defaults"]["pred_hidden"],
    num_decoder_layers=cfg["decoder"]["prednet"]["pred_rnn_layers"],
    durations=cfg["model_defaults"]["tdt_durations"],
    encoder_config=dict(
        hidden_size=enc["d_model"], num_hidden_layers=enc["n_layers"], num_attention_heads=enc["n_heads"],
        intermediate_size=enc["d_model"] * enc["ff_expansion_factor"], conv_kernel_size=enc["conv_kernel_size"],
        subsampling_factor=enc["subsampling_factor"], subsampling_conv_channels=enc["subsampling_conv_channels"],
        num_mel_bins=enc["feat_in"], attention_bias=enc.get("use_bias", True), convolution_bias=enc.get("use_bias", True),
        scale_input=enc.get("xscaling", False),
    ),
)
model = ParakeetForTDT(config).eval()
model.generation_config.decoder_start_token_id = vocab
model.generation_config.bos_token_id = vocab
mine = model.state_dict()
loaded, missing = 0, []
new = {}
for k, v in mine.items():
    try:
        nk = cp._hf_to_nemo_key(k)
    except KeyError:
        missing.append(k)
        continue
    if nk in sd:
        t = sd[nk].float()
        new[k] = t.reshape(v.shape) if t.numel() == v.numel() else t
        loaded += 1
    else:
        missing.append(f"{k} -> {nk}")
print("loaded", loaded, "of", len(mine), "missing", missing[:10], flush=True)
print(model.load_state_dict(new, strict=False))

fe = ParakeetFeatureExtractor(feature_size=enc["feat_in"], sampling_rate=16000)
res = {}
for clipf in clips:
    a, _ = sf.read(clipf, dtype="float32")
    inp = fe(a, sampling_rate=16000, return_tensors="pt")
    ids = []
    with torch.no_grad():
        enc_out = model.get_audio_features(input_features=inp["input_features"], attention_mask=inp.get("attention_mask")).pooler_output[0]
        T = enc_out.shape[0]
        D = len(config.durations)
        h = c = None
        last = vocab
        t = 0
        sym = 0
        def step(tok, h, c):
            e = model.decoder.embedding(torch.tensor([[tok]]))
            out, (h2, c2) = model.decoder.lstm(e, None if h is None else (h, c))
            return model.decoder.decoder_projector(out)[0, 0], h2, c2
        dec, h_new, c_new = step(last, h, c)
        h, c = h_new, c_new
        while t < T:
            lg = model.joint.head(model.joint.activation(enc_out[t] + dec))
            tok = int(lg[:vocab + 1].argmax()); dur = int(lg[vocab + 1:].argmax())
            dur = config.durations[dur]
            if tok == vocab:
                t += max(dur, 1); sym = 0
            else:
                ids.append(tok)
                dec, h, c = step(tok, h, c)
                t += dur
                sym = sym + 1 if dur == 0 else 0
                if sym >= 10:
                    t += 1; sym = 0
    ids = [i for i in ids if 0 <= i < vocab]
    res[clipf.rsplit("/", 1)[-1][:-4]] = sp.DecodeIds(ids)
    print(clipf.rsplit("/", 1)[-1], res[clipf.rsplit("/", 1)[-1][:-4]], flush=True)
json.dump(res, open(out, "w"), ensure_ascii=False)
