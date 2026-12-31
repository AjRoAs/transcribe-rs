#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf", "numpy"]
# ///
"""Convert a Hugging Face `WhisperForConditionalGeneration` checkpoint to the GGUF
layout the `whisper` family reads.

    uv run scripts/convert-whisper-hf.py MODEL_DIR OUT.gguf [--name NAME] [--license ID] [--f32]

MODEL_DIR holds `config.json`, `generation_config.json`, `tokenizer.json` and one
`model.safetensors`. Checkpoints saved with bitsandbytes' 8-bit linears are read too:
their weights are scaled back to floats, which does not undo the rounding.

Weights are written as F16 (F32 with --f32); quantize with `transcribe-quantize`.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import gguf
import numpy as np
from gguf import GGUFValueType, LlamaFileType

DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I8": "i1", "U8": "u1"}
ATTN = [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("out_proj", "out")]


class SafeTensors:
    def __init__(self, path: Path):
        with open(path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
        self.used: set[str] = set()

    def raw(self, name: str) -> np.ndarray:
        info = self.header[name]
        self.used.add(name)
        if info["dtype"] not in DTYPES:
            sys.exit(f"{name}: unsupported dtype {info['dtype']}")
        start, end = info["data_offsets"]
        return np.frombuffer(self.data[start:end], DTYPES[info["dtype"]]).reshape(info["shape"])

    def float(self, name: str) -> np.ndarray:
        x = self.raw(name)
        if x.dtype.kind == "f":
            return x.astype(np.float32)
        # bitsandbytes LLM.int8(): each row is i8 * SCB / 127.
        stem = name.removesuffix(".weight")
        if x.dtype != np.int8 or f"{stem}.SCB" not in self.header:
            sys.exit(f"{name}: integer weights that are not bitsandbytes 8-bit")
        if f"{stem}.weight_format" in self.header and self.raw(f"{stem}.weight_format").any():
            sys.exit(f"{name}: only the row weight format is supported")
        return x.astype(np.float32) * (self.raw(f"{stem}.SCB").astype(np.float32)[:, None] / 127.0)


def tensor_names(cfg: dict) -> list[tuple[str, str]]:
    """(Hugging Face, GGUF) names of every tensor."""
    out = []

    def pair(src: str, dst: str, bias: bool = True) -> None:
        out.append((f"{src}.weight", f"{dst}.weight"))
        if bias:
            out.append((f"{src}.bias", f"{dst}.bias"))

    def attention(src: str, dst: str) -> None:
        for s, d in ATTN:
            pair(f"{src}.{s}", f"{dst}.{d}", bias=s != "k_proj")

    def ffn(src: str, dst: str) -> None:
        pair(f"{src}.final_layer_norm", f"{dst}.norm_ffn")
        pair(f"{src}.fc1", f"{dst}.ffn.fc1")
        pair(f"{src}.fc2", f"{dst}.ffn.fc2")

    pair("model.encoder.conv1", "enc.conv.0")
    pair("model.encoder.conv2", "enc.conv.1")
    pair("model.encoder.embed_positions", "enc.pos_emb", bias=False)
    pair("model.encoder.layer_norm", "enc.final_norm")
    for i in range(cfg["encoder_layers"]):
        src, dst = f"model.encoder.layers.{i}", f"enc.blocks.{i}"
        pair(f"{src}.self_attn_layer_norm", f"{dst}.norm_attn")
        attention(f"{src}.self_attn", f"{dst}.attn")
        ffn(src, dst)
    pair("model.decoder.embed_tokens", "dec.token_embd", bias=False)
    pair("model.decoder.embed_positions", "dec.pos_emb", bias=False)
    pair("model.decoder.layer_norm", "dec.final_norm")
    for i in range(cfg["decoder_layers"]):
        src, dst = f"model.decoder.layers.{i}", f"dec.blocks.{i}"
        pair(f"{src}.self_attn_layer_norm", f"{dst}.norm_self")
        attention(f"{src}.self_attn", f"{dst}.self_attn")
        pair(f"{src}.encoder_attn_layer_norm", f"{dst}.norm_cross")
        attention(f"{src}.encoder_attn", f"{dst}.cross_attn")
        ffn(src, dst)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert a Hugging Face Whisper checkpoint to GGUF.")
    ap.add_argument("model", type=Path, help="folder with the checkpoint")
    ap.add_argument("output", type=Path, help="output .gguf path")
    ap.add_argument("--name", help="display name (default: the folder's name)")
    ap.add_argument("--license", help="SPDX id to record")
    ap.add_argument("--f32", action="store_true", help="write F32 instead of F16")
    a = ap.parse_args()

    read = lambda f: json.loads((a.model / f).read_text(encoding="utf-8"))
    cfg, gen, tok = read("config.json"), read("generation_config.json"), read("tokenizer.json")
    weights = SafeTensors(a.model / "model.safetensors")
    if not cfg.get("tie_word_embeddings", True):
        sys.exit("untied output embeddings are not supported")

    n_vocab = cfg["vocab_size"]
    ids = dict(tok["model"]["vocab"])
    ids.update({t["content"]: t["id"] for t in tok["added_tokens"]})
    tokens: list[str | None] = [None] * n_vocab  # Whisper has a token that is ""
    for text, i in ids.items():
        if i < n_vocab:
            tokens[i] = text
    if None in tokens:
        sys.exit(f"the tokenizer has no token {tokens.index(None)}")
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    languages = sorted(t[2:-2] for t in gen["lang_to_id"])

    # Every tensor is read before the file is created, so a bad checkpoint leaves none.
    tensors = [(dst, weights.float(src)) for src, dst in tensor_names(cfg)]
    left = {n for n in weights.header if not n.endswith((".SCB", ".weight_format"))} - weights.used
    if left - {"proj_out.weight"}:
        sys.exit(f"tensors with no place in the GGUF: {sorted(left)[:5]}")

    name = a.name or a.model.resolve().name
    w = gguf.GGUFWriter(str(a.output), "whisper")
    w.add_string("general.name", name)
    w.add_string("general.basename", "whisper")
    if a.license:
        w.add_string("general.license", a.license)
    w.add_array("general.languages", languages)
    w.add_string("stt.variant", name.lower().replace(" ", "-"))
    w.add_bool("stt.capability.lang_detect", True)
    w.add_bool("stt.capability.translate", True)
    w.add_bool("stt.capability.timestamps", True)

    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "gpt2")
    w.add_uint32("tokenizer.ggml.bos_token_id", gen["bos_token_id"])
    w.add_uint32("tokenizer.ggml.eos_token_id", gen["eos_token_id"])
    w.add_uint32("tokenizer.ggml.padding_token_id", gen.get("pad_token_id", gen["eos_token_id"]))
    w.add_bool("tokenizer.ggml.add_bos_token", False)

    for side, positions in (("encoder", "source"), ("decoder", "target")):
        p = f"stt.whisper.{side}"
        w.add_uint32(f"{p}.n_layers", cfg[f"{side}_layers"])
        w.add_uint32(f"{p}.d_model", cfg["d_model"])
        w.add_uint32(f"{p}.n_heads", cfg[f"{side}_attention_heads"])
        w.add_uint32(f"{p}.ffn_dim", cfg[f"{side}_ffn_dim"])
        w.add_uint32(f"{p}.max_{positions}_positions", cfg[f"max_{positions}_positions"])
        w.add_string(f"{p}.activation", cfg["activation_function"])
    w.add_uint32("stt.whisper.encoder.num_mel_bins", cfg["num_mel_bins"])
    w.add_uint32("stt.whisper.decoder.vocab_size", n_vocab)
    w.add_bool("stt.whisper.decoder.tie_word_embeddings", True)
    w.add_bool("stt.whisper.decoder.scale_embedding", cfg.get("scale_embedding", False))
    w.add_uint32("stt.whisper.decoder_start_token_id", gen["decoder_start_token_id"])
    w.add_uint32("stt.whisper.sot_token_id", gen["decoder_start_token_id"])
    w.add_uint32("stt.whisper.no_timestamps_token_id", gen["no_timestamps_token_id"])
    w.add_uint32("stt.whisper.transcribe_token_id", gen["task_to_id"]["transcribe"])
    w.add_uint32("stt.whisper.translate_token_id", gen["task_to_id"]["translate"])
    w.add_uint32("stt.whisper.prev_sot_token_id", gen["prev_sot_token_id"])
    int32s = dict(vtype=GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    for key in ("suppress_tokens", "begin_suppress_tokens"):
        if gen.get(key):  # GGUF has no empty arrays
            w.add_key_value(f"stt.whisper.{key}", gen[key], **int32s)

    # Whisper's feature extractor, the same for every size but for the mel count.
    w.add_string("stt.frontend.type", "mel")
    for key, value in {
        "num_mels": cfg["num_mel_bins"], "sample_rate": 16000, "n_fft": 400, "win_length": 400,
        "hop_length": 160, "chunk_length": 30, "n_samples": 480000, "nb_max_frames": 3000,
    }.items():
        w.add_uint32(f"stt.frontend.{key}", value)
    w.add_string("stt.frontend.window", "hann_periodic")
    w.add_string("stt.frontend.normalize", "whisper_logmel")
    w.add_string("stt.frontend.pad_mode", "reflect")
    w.add_string("stt.frontend.mel_norm", "slaney")
    w.add_bool("stt.frontend.center", True)
    w.add_float32("stt.frontend.f_min", 0.0)
    w.add_float32("stt.frontend.f_max", 8000.0)
    w.add_uint32("general.file_type", int(LlamaFileType.ALL_F32 if a.f32 else LlamaFileType.MOSTLY_F16))

    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_key_value("tokenizer.ggml.token_type", [1] * n_vocab, **int32s)
    w.add_array("tokenizer.ggml.merges", merges)

    for dst, x in tensors:
        # Matrices only: norms, biases, convs and position tables stay F32.
        half = not a.f32 and x.ndim == 2 and "pos_emb" not in dst
        w.add_tensor(dst, x.astype(np.float16) if half else x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e6:.0f} MB, {len(tensors)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
