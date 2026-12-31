#!/usr/bin/env python3
"""Convert a NeMo `.nemo` Parakeet (TDT / RNNT / CTC) archive directly to the GGUF
layout the `parakeet` family reads, without installing NeMo.

    convert-nemo.py MODEL.nemo OUT.gguf [--name NAME] [--languages en,es] [--clean-mode] [--unsafe-pickle]

A `.nemo` file is a tar of `model_config.yaml`, `model_weights.ckpt`, and a SentencePiece
`*_tokenizer.model`. Weights are loaded with `torch.load(weights_only=True)` so anything
that would execute code in the pickle is refused (pass `--unsafe-pickle` only for a
checkpoint you trust).

For checkpoints with a `clean_mode.*` adapter (e.g. TranscribePsy2-0.6B), the adapter is
dropped by default or folded into the weights with `--clean-mode`.

Needs torch, numpy, gguf, sentencepiece, pyyaml.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
from pathlib import Path

import gguf
import numpy as np
import sentencepiece as spm
import torch
import yaml
from gguf import GGUFValueType, LlamaFileType

ARCH = "parakeet"
CLEAN_PREFIX = "clean_mode."
LSTM = "decoder.prediction.dec_rnn.lstm"

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6

_LANG_TAG_RE = re.compile(r"^<[a-z]{2,3}-[A-Za-z]{2,4}>$")

BULK_KV_KEYS = (
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.chat_template",
)

_NORMALIZE_ALIASES = {
    None: "none", "": "none", "NA": "none", "none": "none", "None": "none",
    "per_feature": "per_feature", "all_features": "global", "global": "global",
    "per_utterance": "per_utterance", "sentence_mean": "sentence_mean",
}

PRE_ENCODE_TABLE = [
    ("encoder.pre_encode.conv.0.weight", "enc.pre_encode.conv.0.weight"),
    ("encoder.pre_encode.conv.0.bias",   "enc.pre_encode.conv.0.bias"),
    ("encoder.pre_encode.conv.2.weight", "enc.pre_encode.conv.2.weight"),
    ("encoder.pre_encode.conv.2.bias",   "enc.pre_encode.conv.2.bias"),
    ("encoder.pre_encode.conv.3.weight", "enc.pre_encode.conv.3.weight"),
    ("encoder.pre_encode.conv.3.bias",   "enc.pre_encode.conv.3.bias"),
    ("encoder.pre_encode.conv.5.weight", "enc.pre_encode.conv.5.weight"),
    ("encoder.pre_encode.conv.5.bias",   "enc.pre_encode.conv.5.bias"),
    ("encoder.pre_encode.conv.6.weight", "enc.pre_encode.conv.6.weight"),
    ("encoder.pre_encode.conv.6.bias",   "enc.pre_encode.conv.6.bias"),
    ("encoder.pre_encode.out.weight",    "enc.pre_encode.out.weight"),
    ("encoder.pre_encode.out.bias",      "enc.pre_encode.out.bias"),
]

ENCODER_BLOCK_TABLE = [
    ("norm_feed_forward1.weight",    "norm_ff1.weight"),
    ("norm_feed_forward1.bias",      "norm_ff1.bias"),
    ("feed_forward1.linear1.weight", "ff1.linear1.weight"),
    ("feed_forward1.linear2.weight", "ff1.linear2.weight"),
    ("norm_self_att.weight",         "norm_attn.weight"),
    ("norm_self_att.bias",           "norm_attn.bias"),
    ("self_attn.linear_q.weight",    "attn.linear_q.weight"),
    ("self_attn.linear_k.weight",    "attn.linear_k.weight"),
    ("self_attn.linear_v.weight",    "attn.linear_v.weight"),
    ("self_attn.linear_out.weight",  "attn.linear_out.weight"),
    ("self_attn.linear_pos.weight",  "attn.linear_pos.weight"),
    ("self_attn.pos_bias_u",         "attn.pos_bias_u"),
    ("self_attn.pos_bias_v",         "attn.pos_bias_v"),
    ("norm_conv.weight",             "norm_conv.weight"),
    ("norm_conv.bias",               "norm_conv.bias"),
    ("conv.pointwise_conv1.weight",  "conv.pointwise1.weight"),
    ("conv.depthwise_conv.weight",   "conv.depthwise.weight"),
    ("conv.pointwise_conv2.weight",  "conv.pointwise2.weight"),
    ("conv.batch_norm.weight",       "conv.bn.weight"),
    ("conv.batch_norm.bias",         "conv.bn.bias"),
    ("norm_feed_forward2.weight",    "norm_ff2.weight"),
    ("norm_feed_forward2.bias",      "norm_ff2.bias"),
    ("feed_forward2.linear1.weight", "ff2.linear1.weight"),
    ("feed_forward2.linear2.weight", "ff2.linear2.weight"),
    ("norm_out.weight",              "norm_out.weight"),
    ("norm_out.bias",                "norm_out.bias"),
]

ENCODER_BLOCK_BIAS_TABLE = [
    ("feed_forward1.linear1.bias", "ff1.linear1.bias"),
    ("feed_forward1.linear2.bias", "ff1.linear2.bias"),
    ("self_attn.linear_q.bias",    "attn.linear_q.bias"),
    ("self_attn.linear_k.bias",    "attn.linear_k.bias"),
    ("self_attn.linear_v.bias",    "attn.linear_v.bias"),
    ("self_attn.linear_out.bias",  "attn.linear_out.bias"),
    ("conv.pointwise_conv1.bias",  "conv.pointwise1.bias"),
    ("conv.depthwise_conv.bias",   "conv.depthwise.bias"),
    ("conv.pointwise_conv2.bias",  "conv.pointwise2.bias"),
    ("feed_forward2.linear1.bias", "ff2.linear1.bias"),
    ("feed_forward2.linear2.bias", "ff2.linear2.bias"),
]

JOINT_TABLE = [
    ("joint.enc.weight",         "joint.enc.weight"),
    ("joint.enc.bias",           "joint.enc.bias"),
    ("joint.pred.weight",        "joint.pred.weight"),
    ("joint.pred.bias",          "joint.pred.bias"),
    ("joint.joint_net.2.weight", "joint.out.weight"),
    ("joint.joint_net.2.bias",   "joint.out.bias"),
]

CTC_HEAD_TABLE = [
    ("decoder.decoder_layers.0.weight", "head.ctc.weight"),
    ("decoder.decoder_layers.0.bias",   "head.ctc.bias"),
]


class _BulkLastGGUFWriter(gguf.GGUFWriter):
    def write_kv_data_to_file(self) -> None:
        for shard in self.kv_data:
            for key in BULK_KV_KEYS:
                if key in shard:
                    shard[key] = shard.pop(key)
        super().write_kv_data_to_file()


def fold_clean_mode(state: dict, adapter: dict, scale: float) -> dict:
    """Fold the clean-mode adapter into the state dict (as qvac's transcribepsy2.py)."""
    decoder_input, joint_hidden = adapter.pop("decoder_input"), adapter.pop("joint_hidden")
    state[f"{LSTM}.bias_ih_l0"] = state[f"{LSTM}.bias_ih_l0"] + state[f"{LSTM}.weight_ih_l0"] @ decoder_input
    state["joint.pred.bias"] = state["joint.pred.bias"] + joint_hidden
    for name in sorted({k.rsplit(".", 1)[0] for k in adapter}):
        key = f"encoder.{name}.weight"
        if key not in state:
            sys.exit(f"clean mode adapts {key}, which the model does not have")
        delta = scale * (adapter[f"{name}.B"] @ adapter[f"{name}.A"])
        state[key] = state[key] + delta.view_as(state[key]).to(state[key].dtype)
    return state


def load_archive(nemo_path: Path, clean_mode: bool, unsafe_pickle: bool):
    with tarfile.open(nemo_path) as tf:
        names = tf.getnames()

        def read(suffix: str) -> bytes:
            for n in names:
                if n.endswith(suffix):
                    f = tf.extractfile(n)
                    assert f is not None
                    return f.read()
            raise FileNotFoundError(f"{nemo_path}: no entry ending in {suffix!r}")

        cfg = yaml.safe_load(read("model_config.yaml"))
        sd = torch.load(
            io.BytesIO(read("model_weights.ckpt")),
            map_location="cpu",
            weights_only=not unsafe_pickle,
        )
        sp_bytes = None
        for n in names:
            if n.endswith("_tokenizer.model") or n.endswith("/tokenizer.model") or n == "tokenizer.model":
                f = tf.extractfile(n)
                assert f is not None
                sp_bytes = f.read()
                break
        if sp_bytes is None:
            raise FileNotFoundError(f"{nemo_path}: no SentencePiece tokenizer.model")

    adapter = {k[len(CLEAN_PREFIX):]: sd.pop(k) for k in [k for k in sd if k.startswith(CLEAN_PREFIX)]}
    if adapter:
        if clean_mode:
            cm = cfg["transcribepsy2"]["clean_mode"]
            sd = fold_clean_mode(sd, adapter, float(cm["alpha"]) / int(cm["rank"]))
            print(f"clean mode folded into the weights ({len(adapter)} adapter tensors)")
        else:
            print(f"dropped {len(adapter)} clean_mode.* tensors (pass --clean-mode to fold them in)")
    elif clean_mode:
        sys.exit("--clean-mode: this archive has no clean_mode.* tensors")
    return cfg, sd, sp_bytes


def extract_tokenizer(sp_bytes: bytes) -> dict:
    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(sp_bytes)
    n = sp.vocab_size()
    tokens, scores, types = [], [], []
    for i in range(n):
        piece = sp.id_to_piece(i)
        tokens.append(piece)
        scores.append(float(sp.get_score(i)))
        if sp.is_unknown(i):
            t = TOKEN_TYPE_UNKNOWN
        elif sp.is_control(i) or _LANG_TAG_RE.match(piece):
            t = TOKEN_TYPE_CONTROL
        elif sp.is_unused(i):
            t = TOKEN_TYPE_UNUSED
        elif sp.is_byte(i):
            t = TOKEN_TYPE_BYTE
        else:
            t = TOKEN_TYPE_NORMAL
        types.append(t)
    tokens.append("<blank>")
    scores.append(0.0)
    types.append(TOKEN_TYPE_CONTROL)

    def opt_id(v: int) -> int | None:
        return v if v >= 0 else None

    return {
        "tokens": tokens, "scores": scores, "types": types,
        "unk_id": opt_id(sp.unk_id()), "bos_id": opt_id(sp.bos_id()),
        "eos_id": opt_id(sp.eos_id()), "blank_id": n,
    }


def _att_context(raw) -> tuple[int, int]:
    if raw is None:
        return -1, -1
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    return int(raw[0]), int(raw[1])


def _conv_context(raw, kernel_size: int) -> tuple[int, int]:
    if raw is None or raw == "same":
        half = (kernel_size - 1) // 2
        return half, half
    if raw == "causal":
        return kernel_size - 1, 0
    return int(raw[0]), int(raw[1])


def size_label(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 100_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M"
    return f"{n / 1e3:.0f}K"


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert a NeMo .nemo Parakeet archive to GGUF.")
    ap.add_argument("nemo", type=Path, help="path to .nemo archive")
    ap.add_argument("output", type=Path, help="output .gguf path")
    ap.add_argument("--name", default=None, help="display name (default: the .nemo file stem)")
    ap.add_argument("--languages", help="comma-separated codes to record, e.g. en,es (the archive does not list them)")
    ap.add_argument("--clean-mode", action="store_true", help="fold clean_mode.* adapter into weights")
    ap.add_argument("--unsafe-pickle", action="store_true", help="allow torch.load(weights_only=False)")
    a = ap.parse_args()

    cfg, sd, sp_bytes = load_archive(a.nemo, clean_mode=a.clean_mode, unsafe_pickle=a.unsafe_pickle)
    tk = extract_tokenizer(sp_bytes)

    enc = cfg["encoder"]
    pre = cfg["preprocessor"]
    dec = cfg.get("decoder") or {}
    joint_cfg = cfg.get("joint") or {}
    md = cfg.get("model_defaults") or {}
    decoding = cfg.get("decoding") or {}

    # Detect head kind: tdt / rnnt / ctc.
    durations = md.get("tdt_durations") or (decoding.get("durations") if isinstance(decoding, dict) else None)
    has_joint = "joint.enc.weight" in sd
    if not has_joint and "decoder.decoder_layers.0.weight" in sd:
        head_kind = "ctc"
    elif durations:
        head_kind = "tdt"
        durations = [int(d) for d in durations]
    else:
        head_kind = "rnnt"
        durations = None

    enc_n_layers = int(enc["n_layers"])
    enc_d_model = int(enc["d_model"])
    enc_n_heads = int(enc["n_heads"])
    enc_d_ff = enc_d_model * int(enc.get("ff_expansion_factor", 4))
    enc_conv_kernel = int(enc["conv_kernel_size"])
    enc_sub_factor = int(enc["subsampling_factor"])
    enc_sub_ch = int(enc["subsampling_conv_channels"])
    enc_pos_max = int(enc.get("pos_emb_max_len", 5000))
    enc_use_bias = bool(enc.get("use_bias", True))
    enc_xscaling = bool(enc.get("xscaling", False))
    enc_conv_norm = str(enc.get("conv_norm_type", "batch_norm"))
    att_left, att_right = _att_context(enc.get("att_context_size"))
    att_style = str(enc.get("att_context_style", "regular"))
    conv_left, conv_right = _conv_context(enc.get("conv_context_size"), enc_conv_kernel)

    sr = int(pre.get("sample_rate", 16000))
    win_len = int(round(float(pre["window_size"]) * sr))
    hop_len = int(round(float(pre["window_stride"]) * sr))
    norm_key = _NORMALIZE_ALIASES.get(pre.get("normalize"))
    if norm_key is None:
        raise ValueError(f"unsupported preprocessor.normalize={pre.get('normalize')!r}")

    name = a.name or a.nemo.stem
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")

    # Build tensor list first so we can compute exact parameter count.
    sd_keys = set(sd.keys())
    tensor_ops: list[tuple[str, tuple[str, ...]]] = []
    for src, dst in PRE_ENCODE_TABLE:
        tensor_ops.append((dst, (src,)))
    use_bn_running = enc_conv_norm == "batch_norm"
    for i in range(enc_n_layers):
        for s_nemo, s_gguf in ENCODER_BLOCK_TABLE:
            tensor_ops.append((f"enc.blocks.{i}.{s_gguf}", (f"encoder.layers.{i}.{s_nemo}",)))
        if use_bn_running:
            tensor_ops.append((f"enc.blocks.{i}.conv.bn.running_mean", (f"encoder.layers.{i}.conv.batch_norm.running_mean",)))
            tensor_ops.append((f"enc.blocks.{i}.conv.bn.running_var",  (f"encoder.layers.{i}.conv.batch_norm.running_var",)))
        if enc_use_bias:
            for s_nemo, s_gguf in ENCODER_BLOCK_BIAS_TABLE:
                tensor_ops.append((f"enc.blocks.{i}.{s_gguf}", (f"encoder.layers.{i}.{s_nemo}",)))

    if head_kind == "ctc":
        for src, dst in CTC_HEAD_TABLE:
            tensor_ops.append((dst, (src,)))
    else:
        pred_n_layers = int((dec.get("prednet") or {}).get("pred_rnn_layers", 2))
        pred_hidden = int(md.get("pred_hidden") or (dec.get("prednet") or {}).get("pred_hidden", 640))
        pred_vocab = int(sd["decoder.prediction.embed.weight"].shape[0])
        joint_hidden = int(md.get("joint_hidden") or (joint_cfg.get("jointnet") or {}).get("joint_hidden", 640))
        joint_out = int(sd["joint.joint_net.2.weight"].shape[0])
        joint_extra = joint_out - pred_vocab
        joint_act = str((joint_cfg.get("jointnet") or {}).get("activation", "relu"))
        max_symbols = int((decoding.get("greedy") or {}).get("max_symbols") or 10)

        tensor_ops.append(("pred.embed.weight", ("decoder.prediction.embed.weight",)))
        for i in range(pred_n_layers):
            tensor_ops.append((f"pred.lstm.{i}.Wx",   (f"{LSTM}.weight_ih_l{i}",)))
            tensor_ops.append((f"pred.lstm.{i}.Wh",   (f"{LSTM}.weight_hh_l{i}",)))
            tensor_ops.append((f"pred.lstm.{i}.bias", (f"{LSTM}.bias_ih_l{i}", f"{LSTM}.bias_hh_l{i}")))
        for src, dst in JOINT_TABLE:
            tensor_ops.append((dst, (src,)))

    for dst, srcs in tensor_ops:
        for k in srcs:
            if k not in sd_keys:
                raise KeyError(f"missing tensor {k!r} for {dst}")

    n_params = sum(int(sd[srcs[0]].numel()) for _, srcs in tensor_ops)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    writer = _BulkLastGGUFWriter(str(a.output), ARCH)
    writer.add_string("general.name", name)
    writer.add_string("general.basename", f"parakeet-{head_kind}")
    writer.add_string("general.size_label", size_label(n_params))
    writer.add_uint32("general.file_type", int(LlamaFileType.ALL_F32))
    if a.languages:
        writer.add_array("general.languages", a.languages.split(","))
    writer.add_string("stt.variant", slug)
    writer.add_bool("stt.capability.translate", False)
    writer.add_bool("stt.capability.lang_detect", False)
    writer.add_bool("stt.capability.streaming", att_style != "regular")
    writer.add_bool("stt.capability.speaker_diarization", False)
    writer.add_string("stt.parakeet.head_kind", head_kind)

    writer.add_string("tokenizer.ggml.model", "bpe")
    if tk["unk_id"] is not None:
        writer.add_uint32("tokenizer.ggml.unknown_token_id", tk["unk_id"])
    if tk["bos_id"] is not None:
        writer.add_uint32("tokenizer.ggml.bos_token_id", tk["bos_id"])
    if tk["eos_id"] is not None:
        writer.add_uint32("tokenizer.ggml.eos_token_id", tk["eos_id"])
    writer.add_uint32("tokenizer.ggml.blank_token_id", tk["blank_id"])
    writer.add_array("tokenizer.ggml.tokens", tk["tokens"])
    writer.add_array("tokenizer.ggml.scores", tk["scores"])
    writer.add_key_value("tokenizer.ggml.token_type", tk["types"], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)

    writer.add_uint32("stt.parakeet.encoder.n_layers", enc_n_layers)
    writer.add_uint32("stt.parakeet.encoder.d_model", enc_d_model)
    writer.add_uint32("stt.parakeet.encoder.n_heads", enc_n_heads)
    writer.add_uint32("stt.parakeet.encoder.d_ff", enc_d_ff)
    writer.add_uint32("stt.parakeet.encoder.conv_kernel", enc_conv_kernel)
    writer.add_uint32("stt.parakeet.encoder.subsampling_factor", enc_sub_factor)
    writer.add_uint32("stt.parakeet.encoder.subsampling_channels", enc_sub_ch)
    writer.add_uint32("stt.parakeet.encoder.pos_emb_max_len", enc_pos_max)
    writer.add_bool("stt.parakeet.encoder.use_bias", enc_use_bias)
    writer.add_bool("stt.parakeet.encoder.xscaling", enc_xscaling)
    writer.add_int32("stt.parakeet.encoder.att_context_left", att_left)
    writer.add_int32("stt.parakeet.encoder.att_context_right", att_right)
    writer.add_string("stt.parakeet.encoder.att_context_style", att_style)
    writer.add_int32("stt.parakeet.encoder.conv_context_left", conv_left)
    writer.add_int32("stt.parakeet.encoder.conv_context_right", conv_right)
    writer.add_string("stt.parakeet.encoder.conv_norm_type", enc_conv_norm)

    if head_kind != "ctc":
        writer.add_uint32("stt.parakeet.predictor.hidden", pred_hidden)
        writer.add_uint32("stt.parakeet.predictor.n_layers", pred_n_layers)
        writer.add_uint32("stt.parakeet.predictor.vocab", pred_vocab)
        writer.add_uint32("stt.parakeet.joint.hidden", joint_hidden)
        writer.add_uint32("stt.parakeet.joint.num_extra_outputs", joint_extra)
        writer.add_string("stt.parakeet.joint.activation", joint_act)
        if durations is not None:
            writer.add_key_value("stt.parakeet.tdt.durations", durations, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
            writer.add_uint32("stt.parakeet.tdt.max_symbols", max_symbols)

    writer.add_string("stt.frontend.type", "mel")
    writer.add_uint32("stt.frontend.num_mels", int(pre["features"]))
    writer.add_uint32("stt.frontend.sample_rate", sr)
    writer.add_uint32("stt.frontend.n_fft", int(pre["n_fft"]))
    writer.add_uint32("stt.frontend.win_length", win_len)
    writer.add_uint32("stt.frontend.hop_length", hop_len)
    writer.add_string("stt.frontend.window", str(pre.get("window", "hann")))
    writer.add_string("stt.frontend.normalize", norm_key)
    writer.add_float32("stt.frontend.dither", float(pre.get("dither", 0.0)))
    writer.add_float32("stt.frontend.pre_emphasis", float(pre.get("preemph", 0.97)))
    writer.add_float32("stt.frontend.f_min", float(pre.get("lowfreq", 0.0) or 0.0))
    writer.add_float32("stt.frontend.f_max", float(pre.get("highfreq") or (sr / 2.0)))

    for dst, srcs in tensor_ops:
        if len(srcs) == 1:
            arr = np.ascontiguousarray(sd[srcs[0]].detach().float().cpu().numpy(), dtype=np.float32)
        else:
            arr = np.ascontiguousarray(
                sd[srcs[0]].detach().float().cpu().numpy() + sd[srcs[1]].detach().float().cpu().numpy(),
                dtype=np.float32,
            )
        writer.add_tensor(dst, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {a.output} ({a.output.stat().st_size / 2**20:.0f} MiB, {len(tensor_ops)} tensors, head={head_kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
