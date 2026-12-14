#!/usr/bin/env python3
"""Convert a Qwen3-ASR style checkpoint to the GGUF layout the `qwen3_asr`
family reads.

    convert-qwen3_asr.py CHECKPOINT_DIR OUT.gguf [--f32] [--variant NAME]

Two checkpoint layouts are accepted, detected from the tensor names:

  * original Qwen release (Qwen/Qwen3-ASR-0.6B, -1.7B):
      config.json {thinker_config: {audio_config, text_config, *_token_id}},
      preprocessor_config.json, vocab.json + merges.txt, tensors `thinker.*`
  * Transformers-native layout (SperoAI/odesa-1-mini and other fine-tunes
    re-exported with transformers >= 5): flat config.json {audio_config,
    text_config, audio_token_id}, processor_config.json {feature_extractor},
    tokenizer.json only, tensors `model.audio_tower.*`,
    `model.language_model.*`, `model.multi_modal_projector.linear_{1,2}`.

The encoder attends inside windows of `n_window_infer` mel frames (about 8 s), as the
Hugging Face and vLLM implementations do; `--full-attention` records whole-clip attention
instead (transcribe.cpp's choice; the two only differ on clips longer than 8 s).

Matrices are written F16 (`--f32` for F32); vectors, biases, norms and conv
kernels stay F32. Needs numpy, safetensors, torch (bf16), gguf.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFWriter
from safetensors import safe_open

AUDIO_TOP = [
    ("conv2d1.weight", "enc.conv.0.weight"), ("conv2d1.bias", "enc.conv.0.bias"),
    ("conv2d2.weight", "enc.conv.1.weight"), ("conv2d2.bias", "enc.conv.1.bias"),
    ("conv2d3.weight", "enc.conv.2.weight"), ("conv2d3.bias", "enc.conv.2.bias"),
    ("conv_out.weight", "enc.conv_out.weight"),
    ("ln_post.weight", "enc.ln_post.weight"), ("ln_post.bias", "enc.ln_post.bias"),
]
# (original name, transformers-native name, gguf name)
PROJ = [
    ("proj1.weight", "linear_1.weight", "enc.proj1.weight"),
    ("proj1.bias", "linear_1.bias", "enc.proj1.bias"),
    ("proj2.weight", "linear_2.weight", "enc.proj2.weight"),
    ("proj2.bias", "linear_2.bias", "enc.proj2.bias"),
]
AUDIO_BLOCK = [
    ("self_attn_layer_norm.weight", "norm_attn.weight"), ("self_attn_layer_norm.bias", "norm_attn.bias"),
    ("self_attn.q_proj.weight", "attn.q.weight"), ("self_attn.q_proj.bias", "attn.q.bias"),
    ("self_attn.k_proj.weight", "attn.k.weight"), ("self_attn.k_proj.bias", "attn.k.bias"),
    ("self_attn.v_proj.weight", "attn.v.weight"), ("self_attn.v_proj.bias", "attn.v.bias"),
    ("self_attn.out_proj.weight", "attn.out.weight"), ("self_attn.out_proj.bias", "attn.out.bias"),
    ("final_layer_norm.weight", "norm_ffn.weight"), ("final_layer_norm.bias", "norm_ffn.bias"),
    ("fc1.weight", "ffn.fc1.weight"), ("fc1.bias", "ffn.fc1.bias"),
    ("fc2.weight", "ffn.fc2.weight"), ("fc2.bias", "ffn.fc2.bias"),
]
TEXT_BLOCK = [
    ("input_layernorm.weight", "norm_attn.weight"),
    ("post_attention_layernorm.weight", "norm_ffn.weight"),
    ("self_attn.q_proj.weight", "attn.q.weight"), ("self_attn.k_proj.weight", "attn.k.weight"),
    ("self_attn.v_proj.weight", "attn.v.weight"), ("self_attn.o_proj.weight", "attn.o.weight"),
    ("self_attn.q_norm.weight", "attn.q_norm.weight"), ("self_attn.k_norm.weight", "attn.k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn.gate.weight"), ("mlp.up_proj.weight", "ffn.up.weight"),
    ("mlp.down_proj.weight", "ffn.down.weight"),
]

TOKEN_NORMAL, TOKEN_CONTROL = 1, 3

LANGUAGE_TO_BCP47 = {
    "Chinese": "zh", "English": "en", "Cantonese": "yue", "Arabic": "ar", "German": "de",
    "French": "fr", "Spanish": "es", "Portuguese": "pt", "Indonesian": "id", "Italian": "it",
    "Korean": "ko", "Russian": "ru", "Thai": "th", "Vietnamese": "vi", "Japanese": "ja",
    "Turkish": "tr", "Hindi": "hi", "Malay": "ms", "Dutch": "nl", "Swedish": "sv",
    "Danish": "da", "Finnish": "fi", "Polish": "pl", "Czech": "cs", "Filipino": "fil",
    "Persian": "fa", "Greek": "el", "Romanian": "ro", "Hungarian": "hu", "Macedonian": "mk",
}


class Source:
    """Tensor access over one or many safetensors files, torch-backed (bf16)."""

    def __init__(self, d: Path):
        index = d / "model.safetensors.index.json"
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.where = {}
        self.handles = []
        for f in files:
            h = safe_open(str(d / f), framework="pt")
            self.handles.append(h)
            for k in h.keys():
                self.where[k] = h
        self.keys = set(self.where)

    def get(self, k) -> np.ndarray:
        return self.where[k].get_tensor(k).float().numpy()


def slaney_mel(sr, n_fft, n_mels, fmin, fmax) -> np.ndarray:
    """librosa.filters.mel(norm='slaney', htk=False), [n_mels, n_fft/2+1]."""
    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        lin = f / (200.0 / 3)
        logstep = np.log(6.4) / 27.0
        return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, lin)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        logstep = np.log(6.4) / 27.0
        return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), (200.0 / 3) * m)

    fft_freqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    mel_f = mel_to_hz(mel_pts)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


def read_tokenizer(d: Path, vocab_size: int):
    """tokens, token types, merges, name->id from vocab.json+merges.txt or tokenizer.json."""
    cfg = json.loads((d / "tokenizer_config.json").read_text())
    added = {}
    if (d / "vocab.json").exists():
        vocab = json.loads((d / "vocab.json").read_text())
        merges = [l.rstrip("\n") for l in (d / "merges.txt").read_text(encoding="utf-8").splitlines()]
        if merges and merges[0].startswith("#"):
            merges = merges[1:]
        for tid, info in (cfg.get("added_tokens_decoder") or {}).items():
            added[int(tid)] = (info["content"], bool(info.get("special", False)))
    else:
        tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        vocab = tj["model"]["vocab"]
        merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
        for a in tj.get("added_tokens", []):
            added[int(a["id"])] = (a["content"], bool(a.get("special", False)))
    by_id = {int(i): (t, False) for t, i in vocab.items()}
    by_id.update(added)
    if max(by_id) + 1 > vocab_size:
        sys.exit(f"tokenizer has id {max(by_id)} but vocab_size={vocab_size}")
    tokens, types = [], []
    for i in range(vocab_size):
        t, special = by_id.get(i, (f"<|unused_{i}|>", False))
        tokens.append(t)
        types.append(TOKEN_CONTROL if special else TOKEN_NORMAL)
    name_to_id = {t: i for i, (t, _) in sorted(by_id.items(), reverse=True)}

    def special_id(field):
        v = cfg.get(field)
        if isinstance(v, dict):
            v = v.get("content")
        return name_to_id.get(v) if v else None

    return tokens, types, merges, special_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--f32", action="store_true", help="store matrices as F32 instead of F16")
    ap.add_argument("--full-attention", action="store_true",
                    help="record full-clip encoder attention (transcribe.cpp's behaviour) instead of the "
                         "windowed attention of the Hugging Face / vLLM encoder (default)")
    ap.add_argument("--variant", default=None, help="stt.variant (default: checkpoint dir name, lower case)")
    a = ap.parse_args()
    d = a.checkpoint

    cfg = json.loads((d / "config.json").read_text())
    thinker = cfg.get("thinker_config", cfg)
    aenc, tdec = thinker["audio_config"], thinker["text_config"]
    if (d / "preprocessor_config.json").exists():
        pre = json.loads((d / "preprocessor_config.json").read_text())
    else:
        pre = json.loads((d / "processor_config.json").read_text())["feature_extractor"]

    src = Source(d)
    native = any(k.startswith("model.audio_tower.") for k in src.keys)
    if native:
        audio_p, text_p, proj_p, proj_i = "model.audio_tower.", "model.language_model.", "model.multi_modal_projector.", 1
    else:
        audio_p, text_p, proj_p, proj_i = "thinker.audio_tower.", "thinker.model.", "thinker.audio_tower.", 0
    print(f"layout: {'transformers-native' if native else 'original thinker'}")

    vocab_size = int(tdec["vocab_size"])
    tokens, types, merges, special_id = read_tokenizer(d, vocab_size)
    audio_pad = int(thinker["audio_token_id"])
    audio_start = thinker.get("audio_start_token_id") or special_id("audio_bos_token")
    audio_end = thinker.get("audio_end_token_id") or special_id("audio_eos_token")
    if audio_start is None or audio_end is None:
        sys.exit("cannot determine audio_start/audio_end token ids")
    if special_id("audio_token") not in (None, audio_pad):
        sys.exit(f"audio_pad id mismatch: config {audio_pad}, tokenizer {special_id('audio_token')}")

    rope = tdec.get("rope_scaling") or {}
    mrope = rope.get("mrope_section") or [24, 20, 20]
    rope_theta = tdec.get("rope_theta") or (tdec.get("rope_parameters") or {}).get("rope_theta")
    if rope_theta is None:
        sys.exit("text_config has no rope_theta")
    sr = int(pre.get("sampling_rate", 16000))
    n_fft, hop, n_mels = int(pre["n_fft"]), int(pre["hop_length"]), int(pre["feature_size"])
    chunk = int(pre.get("chunk_length", 30))
    n_samples = int(pre.get("n_samples", chunk * sr))
    variant = a.variant or d.name.lower()

    enc_layers, dec_layers = int(aenc["encoder_layers"]), int(tdec["num_hidden_layers"])
    w = GGUFWriter(str(a.output), "qwen3_asr")
    w.add_name(d.name)
    w.add_string("stt.variant", variant)
    w.add_bool("stt.capability.lang_detect", True)
    languages = cfg.get("support_languages")
    if languages:
        w.add_array("general.languages", [LANGUAGE_TO_BCP47.get(str(x), str(x)) for x in languages])
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "qwen2")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", types)
    w.add_array("tokenizer.ggml.merges", merges)
    for key, field in (("eos_token_id", "eos_token"), ("padding_token_id", "pad_token"), ("bos_token_id", "bos_token")):
        v = special_id(field)
        if v is not None:
            w.add_uint32(f"tokenizer.ggml.{key}", int(v))
    w.add_bool("tokenizer.ggml.add_bos_token", False)
    for name in ("chat_template.jinja", "chat_template.json"):
        p = d / name
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            w.add_string("tokenizer.chat_template", json.loads(txt)["chat_template"] if name.endswith("json") else txt)
            break

    E = "stt.qwen3_asr.encoder."
    D = "stt.qwen3_asr.decoder."
    w.add_uint32(E + "n_layers", enc_layers)
    w.add_uint32(E + "d_model", int(aenc["d_model"]))
    w.add_uint32(E + "n_heads", int(aenc["encoder_attention_heads"]))
    w.add_uint32(E + "ffn_dim", int(aenc["encoder_ffn_dim"]))
    w.add_uint32(E + "num_mel_bins", int(aenc["num_mel_bins"]))
    w.add_uint32(E + "downsample_hidden", int(aenc["downsample_hidden_size"]))
    w.add_uint32(E + "output_dim", int(aenc["output_dim"]))
    w.add_uint32(E + "max_source_positions", int(aenc.get("max_source_positions", 1500)))
    w.add_uint32(E + "n_window", int(aenc["n_window"]))
    w.add_uint32(E + "n_window_infer", int(aenc["n_window_infer"]))
    w.add_uint32(E + "conv_chunksize", int(aenc["conv_chunksize"]))
    w.add_string(E + "activation", str(aenc["activation_function"]).lower())
    w.add_bool(E + "windowed_attention", not a.full_attention)
    w.add_uint32(D + "n_layers", dec_layers)
    w.add_uint32(D + "hidden_size", int(tdec["hidden_size"]))
    w.add_uint32(D + "intermediate_size", int(tdec["intermediate_size"]))
    w.add_uint32(D + "n_heads", int(tdec["num_attention_heads"]))
    w.add_uint32(D + "n_kv_heads", int(tdec["num_key_value_heads"]))
    w.add_uint32(D + "head_dim", int(tdec["head_dim"]))
    w.add_string(D + "hidden_act", str(tdec["hidden_act"]).lower())
    w.add_float32(D + "rms_norm_eps", float(tdec["rms_norm_eps"]))
    w.add_float32(D + "rope_theta", float(rope_theta))
    w.add_uint32(D + "rope_mrope_section_t", int(mrope[0]))
    w.add_uint32(D + "rope_mrope_section_h", int(mrope[1]))
    w.add_uint32(D + "rope_mrope_section_w", int(mrope[2]))
    w.add_bool(D + "rope_mrope_interleaved", bool(rope.get("mrope_interleaved", True)))
    w.add_uint32(D + "max_position_embeddings", int(tdec["max_position_embeddings"]))
    w.add_bool(D + "tie_word_embeddings", bool(tdec.get("tie_word_embeddings", True)))
    w.add_uint32(D + "vocab_size", vocab_size)
    w.add_uint32("stt.qwen3_asr.audio_token_id", audio_pad)
    w.add_uint32("stt.qwen3_asr.audio_start_token_id", int(audio_start))
    w.add_uint32("stt.qwen3_asr.audio_end_token_id", int(audio_end))
    F = "stt.frontend."
    w.add_string(F + "type", "mel")
    w.add_uint32(F + "num_mels", n_mels)
    w.add_uint32(F + "sample_rate", sr)
    w.add_uint32(F + "n_fft", n_fft)
    w.add_uint32(F + "win_length", n_fft)
    w.add_uint32(F + "hop_length", hop)
    w.add_string(F + "window", "hann_periodic")
    w.add_string(F + "normalize", "per_utterance")
    w.add_float32(F + "dither", float(pre.get("dither", 0.0)))
    w.add_float32(F + "pre_emphasis", 0.0)
    w.add_float32(F + "f_min", 0.0)
    w.add_float32(F + "f_max", sr / 2.0)
    w.add_string(F + "pad_mode", "reflect")
    w.add_bool(F + "center", True)
    w.add_string(F + "mel_norm", "slaney")
    w.add_uint32(F + "chunk_length", chunk)
    w.add_uint32(F + "n_samples", n_samples)
    w.add_uint32(F + "nb_max_frames", int(pre.get("nb_max_frames", n_samples // hop)))

    big = np.float32 if a.f32 else np.float16
    used = set()

    def put(src_key, dst, matrix):
        if src_key not in src.keys:
            sys.exit(f"checkpoint is missing tensor {src_key!r}")
        arr = np.ascontiguousarray(src.get(src_key))
        used.add(src_key)
        w.add_tensor(dst, arr.astype(big if matrix and arr.ndim == 2 else np.float32))

    w.add_tensor("frontend.mel_filterbank", slaney_mel(sr, n_fft, n_mels, 0.0, sr / 2.0))
    w.add_tensor("frontend.window", (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32))
    for s, dst in AUDIO_TOP:
        put(audio_p + s, dst, True)
    for orig, nat, dst in PROJ:
        put(proj_p + (nat if native else orig), dst, True)
    for i in range(enc_layers):
        for s, dst in AUDIO_BLOCK:
            put(f"{audio_p}layers.{i}.{s}", f"enc.blocks.{i}.{dst}", True)
    put(text_p + "embed_tokens.weight", "dec.token_embd.weight", True)
    put(text_p + "norm.weight", "dec.output_norm.weight", True)
    for i in range(dec_layers):
        for s, dst in TEXT_BLOCK:
            put(f"{text_p}layers.{i}.{s}", f"dec.blocks.{i}.{dst}", True)

    rest = sorted(k for k in src.keys - used if not k.endswith("lm_head.weight"))
    if rest:
        print(f"warning: {len(rest)} unused tensors, e.g. {rest[:5]}", file=sys.stderr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output} ({a.output.stat().st_size / 2**20:.0f} MiB, {len(used)} tensors + frontend)")


if __name__ == "__main__":
    main()
