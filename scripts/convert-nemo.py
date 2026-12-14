#!/usr/bin/env python3
"""Convert a NeMo `.nemo` Parakeet (TDT) archive to a GGUF the `parakeet` family reads,
without installing NeMo.

    convert-nemo.py MODEL.nemo OUT.gguf [--like parakeet-tdt-0.6b-v3] [--name NAME]
                    [--clean-mode] [--reference DIR]

A `.nemo` file is a tar of `model_config.yaml`, `model_weights.ckpt`, and a SentencePiece
`*_tokenizer.model`. The weights are read with `torch.load(weights_only=True)`: a state dict
of tensors loads, anything that would run code in the pickle is refused (use
`--unsafe-pickle` only for an archive you trust).

The tensor mapping, hyper-parameters and tokenizer come from transcribe.cpp's
`convert-parakeet.py` (`--reference DIR` = its `scripts/`, default `/tmp/transcribe.cpp/scripts`);
this wrapper only (1) reads the archive safely, (2) registers a profile for checkpoints that
reuse an existing architecture (`--like`, default `parakeet-tdt-0.6b-v3`: fine-tunes such as
TranscribePsy2-0.6B), and (3) for checkpoints with a `clean_mode.*` adapter (TranscribePsy2)
either drops it or, with `--clean-mode`, folds it into the weights like the model's own
`transcribepsy2.py` does.

Needs torch, numpy, gguf, sentencepiece, omegaconf, pyyaml.
"""
import argparse
import importlib.util
import io
import re
import sys
import tarfile
import tempfile
from pathlib import Path

CLEAN_PREFIX = "clean_mode."
LSTM = "decoder.prediction.dec_rnn.lstm"


def fold_clean_mode(state, adapter, scale):
    """Add the clean-mode adapter into the state dict (as qvac's transcribepsy2.py)."""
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


def _archive_vocab_size(path):
    import yaml

    with tarfile.open(path) as tf:
        for n in tf.getnames():
            if n.endswith("model_config.yaml"):
                cfg = yaml.safe_load(tf.extractfile(n).read())
                return int(cfg.get("decoder", {}).get("vocab_size") or 0)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nemo", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--like", default="parakeet-tdt-0.6b-v3", help="reference profile with the same architecture")
    ap.add_argument("--name", default=None, help="variant / display name (default: the .nemo file stem)")
    ap.add_argument("--clean-mode", action="store_true", help="fold the clean_mode.* adapter into the weights")
    ap.add_argument("--unsafe-pickle", action="store_true", help="allow torch.load(weights_only=False)")
    ap.add_argument("--reference", type=Path, default=Path("/tmp/transcribe.cpp/scripts"))
    a = ap.parse_args()

    script = a.reference / "convert-parakeet.py"
    if not script.exists():
        sys.exit(f"{script} not found (pass --reference DIR with transcribe.cpp's scripts/)")
    import torch

    sys.path.insert(0, str(a.reference))
    spec = importlib.util.spec_from_file_location("convert_parakeet", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    name = a.name or a.nemo.stem
    slug = re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")
    if slug not in mod.VARIANT_PROFILES:
        if a.like not in mod.VARIANT_PROFILES:
            sys.exit(f"--like {a.like!r}: unknown profile; known: {sorted(mod.VARIANT_PROFILES)}")
        prof = dict(mod.VARIANT_PROFILES[a.like])
        # Fine-tunes may grow the vocabulary (TranscribePsy2: 8192 -> 8202): the model config knows.
        cfg_vocab = _archive_vocab_size(a.nemo)
        prof.update(variant=slug, display_name=name, prefer_direct_load=True)
        if cfg_vocab:
            prof["expected_vocab_size"] = cfg_vocab
        prof.pop("hf_revision", None)
        mod.VARIANT_PROFILES[slug] = prof

    def load_archive(nemo_path):
        import yaml

        with tarfile.open(nemo_path) as tf:
            def read(suffix):
                for n in tf.getnames():
                    if n.endswith(suffix):
                        return tf.extractfile(n).read()
                raise FileNotFoundError(f"{nemo_path}: no entry ending in {suffix!r}")

            cfg = yaml.safe_load(read("model_config.yaml"))
            sd = torch.load(io.BytesIO(read("model_weights.ckpt")), map_location="cpu",
                            weights_only=not a.unsafe_pickle)
            sp = next((tf.extractfile(n).read() for n in tf.getnames()
                       if n.endswith("_tokenizer.model") or n.endswith("/tokenizer.model")), None)
            if sp is None:
                raise FileNotFoundError(f"{nemo_path}: no SentencePiece tokenizer.model")
        adapter = {k[len(CLEAN_PREFIX):]: sd.pop(k) for k in [k for k in sd if k.startswith(CLEAN_PREFIX)]}
        if adapter:
            if a.clean_mode:
                cm = cfg["transcribepsy2"]["clean_mode"]
                sd = fold_clean_mode(sd, adapter, float(cm["alpha"]) / int(cm["rank"]))
                print(f"clean mode folded into the weights ({len(adapter)} adapter tensors)")
            else:
                print(f"dropped {len(adapter)} clean_mode.* tensors (pass --clean-mode to fold them in)")
        elif a.clean_mode:
            sys.exit("--clean-mode: this archive has no clean_mode.* tensors")
        return cfg, sd, sp

    mod._load_nemo_archive_directly = load_archive

    # The reference derives the variant from the output directory name.
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / slug / f"{slug}.gguf"
        staged.parent.mkdir()
        mod.convert(str(a.nemo.resolve()), staged)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(a.output) if staged.stat().st_dev == a.output.parent.stat().st_dev else a.output.write_bytes(staged.read_bytes())
    print(f"wrote {a.output} ({a.output.stat().st_size / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
