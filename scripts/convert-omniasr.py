#!/usr/bin/env python3
"""Convert a Hugging Face omniASR checkpoint (hf-audio/omniasr-*) to GGUF.

    convert-omniasr.py CHECKPOINT_DIR OUT.gguf [--f16]

- `OmniASRForCTC` (omniasr-ctc-{300m,1b,3b,7b}-v2) -> `wav2vec2` architecture
  (the CTC family already in transcribe-rs).
- `OmniASRForConditionalGeneration` (omniasr-llm-*) -> `omniasr` architecture:
  the same wav2vec2 encoder (pre-LN, layer-norm front end), a linear
  projector, and a Llama decoder prompted with
  `[audio frames] <extra_id_0> <|lang:xxx|> <s>`.

CHECKPOINT_DIR holds config.json, model.safetensors, tokenizer.json and
processor_config.json. Needs numpy, safetensors, gguf. Tensors are read one
at a time (a 7B checkpoint does not have to fit in RAM twice).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
from gguf import GGUFWriter
from safetensors import safe_open

# transformers' OmniASRProcessor.ISO_639_1_TO_LANGUAGE: `-l en` -> eng_latn.
ISO_639_1 = {
    "ab": "abk_cyrl", "af": "afr_latn", "ak": "aka_latn", "am": "amh_ethi", "an": "arg_latn", "ar": "arb_arab",
    "as": "asm_beng", "av": "ava_cyrl", "ay": "ayr_latn", "az": "aze_latn", "ba": "bak_cyrl", "be": "bel_cyrl",
    "bg": "bul_cyrl", "bi": "bis_latn", "bm": "bam_latn", "bn": "ben_beng", "bo": "bod_tibt", "br": "bre_latn",
    "bs": "bos_latn", "ca": "cat_latn", "ce": "che_cyrl", "cs": "ces_latn", "cv": "chv_cyrl", "cy": "cym_latn",
    "da": "dan_latn", "de": "deu_latn", "dv": "div_thaa", "dz": "dzo_tibt", "ee": "ewe_latn", "el": "ell_grek",
    "en": "eng_latn", "eo": "epo_latn", "es": "spa_latn", "et": "ekk_latn", "eu": "eus_latn", "fa": "fas_arab",
    "ff": "ful_latn", "fi": "fin_latn", "fj": "fij_latn", "fo": "fao_latn", "fr": "fra_latn", "fy": "fry_latn",
    "ga": "gle_latn", "gl": "glg_latn", "gn": "grn_latn", "gu": "guj_gujr", "gv": "glv_latn", "ha": "hau_latn",
    "he": "heb_hebr", "hi": "hin_deva", "hr": "hrv_latn", "ht": "hat_latn", "hu": "hun_latn", "hy": "hye_armn",
    "hz": "her_latn", "ia": "ina_latn", "id": "ind_latn", "ig": "ibo_latn", "ik": "ipk_latn", "is": "isl_latn",
    "it": "ita_latn", "ja": "jpn_jpan", "jv": "jav_latn", "ka": "kat_geor", "ki": "kik_latn", "kj": "kua_latn",
    "kk": "kaz_cyrl", "km": "khm_khmr", "kn": "kan_knda", "ko": "kor_hang", "kr": "knc_latn", "ks": "kas_arab",
    "ku": "kur_arab", "kv": "kpv_cyrl", "kw": "cor_latn", "ky": "kir_cyrl", "la": "lat_latn", "lb": "ltz_latn",
    "lg": "lug_latn", "ln": "lin_latn", "lo": "lao_laoo", "lt": "lit_latn", "lv": "lav_latn", "mg": "mlg_latn",
    "mh": "mah_latn", "mi": "mri_latn", "mk": "mkd_cyrl", "ml": "mal_mlym", "mn": "mon_cyrl", "mr": "mar_deva",
    "ms": "zsm_latn", "mt": "mlt_latn", "my": "mya_mymr", "nb": "nob_latn", "ne": "nep_deva", "ng": "ndo_latn",
    "nl": "nld_latn", "nn": "nno_latn", "no": "nob_latn", "ny": "nya_latn", "oc": "oci_latn", "om": "orm_latn",
    "or": "ory_orya", "os": "oss_cyrl", "pa": "pan_guru", "pl": "pol_latn", "ps": "pus_arab", "pt": "por_latn",
    "rn": "run_latn", "ro": "ron_latn", "ru": "rus_cyrl", "rw": "kin_latn", "sc": "srd_latn", "sd": "snd_arab",
    "sg": "sag_latn", "si": "sin_sinh", "sk": "slk_latn", "sl": "slv_latn", "sm": "smo_latn", "sn": "sna_latn",
    "so": "som_latn", "sq": "als_latn", "sr": "srp_cyrl", "su": "sun_latn", "sv": "swe_latn", "sw": "swh_latn",
    "ta": "tam_taml", "te": "tel_telu", "tg": "tgk_cyrl", "th": "tha_thai", "ti": "tir_ethi", "tk": "tuk_latn",
    "tl": "tgl_latn", "tn": "tsn_latn", "tr": "tur_latn", "ts": "tso_latn", "tt": "tat_cyrl", "tw": "twi_latn",
    "ug": "uig_arab", "uk": "ukr_cyrl", "ur": "urd_arab", "uz": "uzb_latn", "vi": "vie_latn", "wo": "wol_latn",
    "xh": "xho_latn", "yi": "ydd_hebr", "yo": "yor_latn", "za": "zyb_latn", "zh": "cmn_hans", "zu": "zul_latn",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--f16", action="store_true", help="store matrices and convs as F16")
    a = ap.parse_args()
    d = a.checkpoint

    cfg = json.loads((d / "config.json").read_text())
    kind = cfg.get("model_type")
    if kind not in ("omniasr", "omniasr_ctc"):
        sys.exit(f"expected an omniASR checkpoint (model_type omniasr / omniasr_ctc), got {kind!r}")
    llm = kind == "omniasr"
    ac = cfg["audio_config"]
    proc = json.loads((d / "processor_config.json").read_text()) if (d / "processor_config.json").exists() else {}
    fe = proc.get("feature_extractor", {})

    tj = json.loads((d / "tokenizer.json").read_text())
    vocab = [p for p, _ in tj["model"]["vocab"]]
    n_vocab = cfg["text_config"]["vocab_size"] if llm else cfg["vocab_size"]
    tokens = vocab + [""] * (n_vocab - len(vocab))
    special = set(range(4))
    for t in tj["added_tokens"]:
        if t["id"] < n_vocab:
            tokens[t["id"]] = t["content"]
            if t.get("special"):
                special.add(t["id"])
    for i, t in enumerate(tokens):
        if not t:
            tokens[i] = f"<unused_{i}>"
            special.add(i)

    f = safe_open(str(d / "model.safetensors"), framework="np")
    names = set(f.keys())

    def t(name):
        return f.get_tensor(name).astype(np.float32)

    w = GGUFWriter(str(a.output), "omniasr" if llm else "wav2vec2")
    w.add_name(d.name)
    w.add_string("stt.variant", d.name.lower())
    # Encoder (wav2vec2 layout: layer-norm front end, pre-LN blocks, final LN).
    n_conv = len(ac["conv_dim"])
    n_layers = ac["num_hidden_layers"]
    w.add_string("stt.wav2vec2.feat_extract_norm", "layer")
    w.add_array("stt.wav2vec2.conv_dim", list(ac["conv_dim"]))
    w.add_array("stt.wav2vec2.conv_kernel", list(ac["conv_kernel"]))
    w.add_array("stt.wav2vec2.conv_stride", list(ac["conv_stride"]))
    w.add_bool("stt.wav2vec2.conv_bias", bool(ac.get("conv_bias", True)))
    w.add_uint32("stt.wav2vec2.hidden_size", ac["hidden_size"])
    w.add_uint32("stt.wav2vec2.n_layers", n_layers)
    w.add_uint32("stt.wav2vec2.n_heads", ac["num_attention_heads"])
    w.add_uint32("stt.wav2vec2.intermediate_size", ac["intermediate_size"])
    w.add_uint32("stt.wav2vec2.pos_conv_kernel", ac["num_conv_pos_embeddings"])
    w.add_uint32("stt.wav2vec2.pos_conv_groups", ac["num_conv_pos_embedding_groups"])
    w.add_bool("stt.wav2vec2.stable_layer_norm", True)
    w.add_float32("stt.wav2vec2.layer_norm_eps", float(ac.get("layer_norm_eps", 1e-5)))
    w.add_bool("stt.wav2vec2.feat_proj_layer_norm", True)
    w.add_bool("stt.wav2vec2.do_normalize", bool(fe.get("do_normalize", True)))
    # OmniASRFeatureExtractor: (x - mean) / sqrt(var + 1e-5).
    w.add_float32("stt.wav2vec2.normalize_eps", 1e-5)
    w.add_uint32("stt.frontend.sample_rate", int(fe.get("sampling_rate", 16000)))
    w.add_uint32("stt.wav2vec2.blank_id", int(cfg.get("blank_token_id", 0)))
    w.add_string("stt.wav2vec2.word_delimiter", " ")
    w.add_string("tokenizer.ggml.model", "char")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [3 if i in special else 1 for i in range(len(tokens))])
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    w.add_uint32("tokenizer.ggml.unknown_token_id", 3)

    big = np.float16 if a.f16 else np.float32

    def put(name, arr, matrix=False):
        w.add_tensor(name, np.ascontiguousarray(arr).astype(big if matrix else np.float32))

    e = "model.audio_tower."
    for i in range(n_conv):
        c = f"{e}subsampling.conv_layers.{i}."
        put(f"fe.conv.{i}.weight", t(c + "conv.weight"), matrix=True)
        if c + "conv.bias" in names:
            put(f"fe.conv.{i}.bias", t(c + "conv.bias"))
        put(f"fe.conv.{i}.norm.weight", t(c + "layer_norm.weight"))
        put(f"fe.conv.{i}.norm.bias", t(c + "layer_norm.bias"))
    for s in ("weight", "bias"):
        put(f"proj.norm.{s}", t(f"{e}subsampling.layer_norm.{s}"))
        put(f"proj.linear.{s}", t(f"{e}subsampling.projection.{s}"), matrix=(s == "weight"))
    put("pos_conv.weight", t(f"{e}encode_positions.conv.weight"), matrix=True)
    put("pos_conv.bias", t(f"{e}encode_positions.conv.bias"))
    for s in ("weight", "bias"):
        put(f"enc.norm.{s}", t(f"{e}layer_norm.{s}"))
    for i in range(n_layers):
        b = f"{e}layers.{i}."
        for nm in ("q", "k", "v", "out"):
            for s in ("weight", "bias"):
                put(f"enc.blocks.{i}.attn.{nm}.{s}", t(f"{b}attention.{nm}_proj.{s}"), matrix=(s == "weight"))
        for s in ("weight", "bias"):
            put(f"enc.blocks.{i}.norm_attn.{s}", t(f"{b}layer_norm.{s}"))
            put(f"enc.blocks.{i}.norm_ffn.{s}", t(f"{b}final_layer_norm.{s}"))
            put(f"enc.blocks.{i}.ffn.fc1.{s}", t(f"{b}feed_forward.intermediate_dense.{s}"), matrix=(s == "weight"))
            put(f"enc.blocks.{i}.ffn.fc2.{s}", t(f"{b}feed_forward.output_dense.{s}"), matrix=(s == "weight"))

    if not llm:
        for s in ("weight", "bias"):
            put(f"head.{s}", t(f"ctc_head.{s}"), matrix=(s == "weight"))
    else:
        tc = cfg["text_config"]
        p = "stt.omniasr.decoder."
        w.add_uint32(p + "n_layers", tc["num_hidden_layers"])
        w.add_uint32(p + "hidden_size", tc["hidden_size"])
        w.add_uint32(p + "intermediate_size", tc["intermediate_size"])
        w.add_uint32(p + "n_heads", tc["num_attention_heads"])
        w.add_uint32(p + "n_kv_heads", tc.get("num_key_value_heads", tc["num_attention_heads"]))
        w.add_uint32(p + "head_dim", tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"])
        w.add_uint32(p + "vocab_size", tc["vocab_size"])
        w.add_float32(p + "rms_norm_eps", float(tc.get("rms_norm_eps", 1e-5)))
        rope = (tc.get("rope_parameters") or {}).get("rope_theta", tc.get("rope_theta", 10000.0))
        w.add_float32(p + "rope_theta", float(rope))
        w.add_uint32(p + "max_position_embeddings", tc.get("max_position_embeddings", 8192))
        find = {tok: i for i, tok in enumerate(tokens)}
        w.add_uint32("stt.omniasr.audio_sep_id", find["<extra_id_0>"])
        # Ids from here on are control tokens the generation config suppresses.
        w.add_uint32("stt.omniasr.first_special_id", len(vocab))
        w.add_array("stt.omniasr.iso639_1", list(ISO_639_1.keys()))
        w.add_array("stt.omniasr.iso639_1_langs", list(ISO_639_1.values()))

        put("mm_proj.weight", t("model.multi_modal_projector.weight"), matrix=True)
        put("mm_proj.bias", t("model.multi_modal_projector.bias"))
        lm = "model.language_model."
        put("dec.token_embd.weight", t(lm + "embed_tokens.weight"), matrix=True)
        put("dec.output.weight", t("lm_head.weight"), matrix=True)
        put("dec.output_norm.weight", t(lm + "norm.weight"))
        for i in range(tc["num_hidden_layers"]):
            b, o = f"{lm}layers.{i}.", f"dec.blocks.{i}."
            put(o + "norm_attn.weight", t(b + "input_layernorm.weight"))
            put(o + "norm_ffn.weight", t(b + "post_attention_layernorm.weight"))
            for src, dst in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "o")):
                put(o + f"attn.{dst}.weight", t(b + f"self_attn.{src}_proj.weight"), matrix=True)
            for nm in ("gate", "up", "down"):
                put(o + f"ffn.{nm}.weight", t(b + f"mlp.{nm}_proj.weight"), matrix=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output} ({a.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
