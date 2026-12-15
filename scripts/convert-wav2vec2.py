#!/usr/bin/env python3
"""Convert a Hugging Face wav2vec2 CTC checkpoint (Wav2Vec2ForCTC) to the GGUF
layout the `wav2vec2` family reads.

    convert-wav2vec2.py CHECKPOINT_DIR OUT.gguf [--f16]

CHECKPOINT_DIR holds config.json, model.safetensors (or pytorch_model.bin),
vocab.json and preprocessor_config.json. Needs numpy, safetensors, gguf.
The weight-normalized positional convolution is folded into one plain weight
here, so the runtime has no weight-norm.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from gguf import GGUFWriter
from safetensors.numpy import load_file


def load_tensors(d: Path):
    st = d / "model.safetensors"
    if st.exists():
        try:
            return load_file(str(st))
        except Exception:
            from safetensors.torch import load_file as tl  # bf16 etc.
            return {k: v.float().numpy() for k, v in tl(str(st)).items()}
    import torch
    sd = torch.load(d / "pytorch_model.bin", map_location="cpu")
    return {k: v.float().numpy() for k, v in sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--f16", action="store_true", help="store matrices and convs as F16")
    a = ap.parse_args()

    cfg = json.loads((a.checkpoint / "config.json").read_text())
    pre = json.loads((a.checkpoint / "preprocessor_config.json").read_text()) if (a.checkpoint / "preprocessor_config.json").exists() else {}
    vocab = json.loads((a.checkpoint / "vocab.json").read_text())
    t = load_tensors(a.checkpoint)
    t = {k[len("wav2vec2."):] if k.startswith("wav2vec2.") else k: v for k, v in t.items()}

    n_conv = cfg["num_feat_extract_layers"]
    n_layers = cfg["num_hidden_layers"]
    if cfg.get("model_type") != "wav2vec2" or "lm_head.weight" not in t:
        sys.exit("expected a Wav2Vec2ForCTC checkpoint (model_type wav2vec2 with lm_head)")

    tokens = [""] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok

    w = GGUFWriter(str(a.output), "wav2vec2")
    w.add_name(a.checkpoint.name)
    w.add_string("stt.wav2vec2.feat_extract_norm", cfg.get("feat_extract_norm", "group"))
    w.add_array("stt.wav2vec2.conv_dim", list(cfg["conv_dim"]))
    w.add_array("stt.wav2vec2.conv_kernel", list(cfg["conv_kernel"]))
    w.add_array("stt.wav2vec2.conv_stride", list(cfg["conv_stride"]))
    w.add_bool("stt.wav2vec2.conv_bias", bool(cfg.get("conv_bias", False)))
    w.add_uint32("stt.wav2vec2.hidden_size", cfg["hidden_size"])
    w.add_uint32("stt.wav2vec2.n_layers", n_layers)
    w.add_uint32("stt.wav2vec2.n_heads", cfg["num_attention_heads"])
    w.add_uint32("stt.wav2vec2.intermediate_size", cfg["intermediate_size"])
    w.add_uint32("stt.wav2vec2.pos_conv_kernel", cfg["num_conv_pos_embeddings"])
    w.add_uint32("stt.wav2vec2.pos_conv_groups", cfg["num_conv_pos_embedding_groups"])
    w.add_bool("stt.wav2vec2.stable_layer_norm", bool(cfg.get("do_stable_layer_norm", False)))
    w.add_float32("stt.wav2vec2.layer_norm_eps", float(cfg.get("layer_norm_eps", 1e-5)))
    w.add_bool("stt.wav2vec2.feat_proj_layer_norm", "feature_projection.layer_norm.weight" in t)
    w.add_bool("stt.wav2vec2.do_normalize", bool(pre.get("do_normalize", True)))
    w.add_uint32("stt.frontend.sample_rate", int(pre.get("sampling_rate", 16000)))
    w.add_uint32("stt.wav2vec2.blank_id", int(cfg.get("pad_token_id", 0)))
    tok_cfg_path = a.checkpoint / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text()) if tok_cfg_path.exists() else {}
    # "|" for the fairseq letter vocabularies, " " for omniASR's character one.
    w.add_string("stt.wav2vec2.word_delimiter", tok_cfg.get("word_delimiter_token") or "|")
    w.add_array("tokenizer.ggml.tokens", tokens)

    big = np.float16 if a.f16 else np.float32

    def put(name, arr, matrix=False):
        arr = np.ascontiguousarray(arr)
        w.add_tensor(name, arr.astype(big if matrix else np.float32))

    # Feature extractor.
    for i in range(n_conv):
        put(f"fe.conv.{i}.weight", t[f"feature_extractor.conv_layers.{i}.conv.weight"], matrix=True)
        if f"feature_extractor.conv_layers.{i}.conv.bias" in t:
            put(f"fe.conv.{i}.bias", t[f"feature_extractor.conv_layers.{i}.conv.bias"])
        for s in ("weight", "bias"):
            k = f"feature_extractor.conv_layers.{i}.layer_norm.{s}"
            if k in t:
                put(f"fe.conv.{i}.norm.{s}", t[k])
    # Feature projection.
    for s in ("weight", "bias"):
        if f"feature_projection.layer_norm.{s}" in t:
            put(f"proj.norm.{s}", t[f"feature_projection.layer_norm.{s}"])
        put(f"proj.linear.{s}", t[f"feature_projection.projection.{s}"], matrix=(s == "weight"))
    # Positional convolution: fold weight norm (dim=2): w = g * v / ||v||.
    p = "encoder.pos_conv_embed.conv."
    if p + "weight_g" in t:
        g, v = t[p + "weight_g"], t[p + "weight_v"]
    else:
        g, v = t[p + "parametrizations.weight.original0"], t[p + "parametrizations.weight.original1"]
    norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=(0, 1), keepdims=True))
    put("pos_conv.weight", (v * (g / norm)).astype(np.float32), matrix=True)
    put("pos_conv.bias", t[p + "bias"])
    for s in ("weight", "bias"):
        put(f"enc.norm.{s}", t[f"encoder.layer_norm.{s}"])
    for i in range(n_layers):
        b = f"encoder.layers.{i}."
        for nm in ("q", "k", "v", "out"):
            for s in ("weight", "bias"):
                put(f"enc.blocks.{i}.attn.{nm}.{s}", t[f"{b}attention.{nm}_proj.{s}"], matrix=(s == "weight"))
        for s in ("weight", "bias"):
            put(f"enc.blocks.{i}.norm_attn.{s}", t[f"{b}layer_norm.{s}"])
            put(f"enc.blocks.{i}.norm_ffn.{s}", t[f"{b}final_layer_norm.{s}"])
            put(f"enc.blocks.{i}.ffn.fc1.{s}", t[f"{b}feed_forward.intermediate_dense.{s}"], matrix=(s == "weight"))
            put(f"enc.blocks.{i}.ffn.fc2.{s}", t[f"{b}feed_forward.output_dense.{s}"], matrix=(s == "weight"))
    for s in ("weight", "bias"):
        put(f"head.{s}", t[f"lm_head.{s}"], matrix=(s == "weight"))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
