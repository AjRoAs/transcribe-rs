#!/usr/bin/env python3
"""Run transcribe.cpp's convert-cohere_v2.py against the RELEASED Hugging Face
processor (transformers >= 5.27, `CohereAsrV2Processor`).

    convert-cohere_v2-hf.py MODEL_DIR OUT.gguf --variant cohere-transcribe-2.0 \
        [--reference /path/to/transcribe.cpp/scripts]

The reference converter was written against a development build of the
processor that exposed `SPM_WORD_START`, `CTC_UNKNOWN_PIECE`,
`TRANSCRIPT_MODES` and `_normalize_ctc_piece`; the released one ships the CTC
vocabulary as `alignment_tokenizer/` instead. This wrapper defines the missing
names and rebuilds `_normalize_ctc_piece` from the shipped alignment tokenizer's
own normalizer. The CTC label set is read straight from the shipped
alignment vocabulary (label = id, blank = the bare word start); `_normalize_ctc_piece`
(NFKC + case folding) only maps main-tokenizer pieces onto it.

Needs torch, transformers, tokenizers, gguf, safetensors, numpy, jinja2.
"""
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

WORD_START = "\u2581"


def main():
    args = sys.argv[1:]
    ref = Path("/tmp/transcribe.cpp/scripts")
    if "--reference" in args:
        i = args.index("--reference")
        ref = Path(args[i + 1])
        del args[i:i + 2]
    script = ref / "convert-cohere_v2.py"
    if not script.exists():
        sys.exit(f"{script} not found (pass --reference DIR with transcribe.cpp's scripts/)")
    model_dir = Path(args[0])

    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P


    def normalize_ctc_piece(piece: str) -> str:
        """A main-tokenizer piece as the CTC head labels it: NFKC and case folding,
        as in the head's training (see `_map_to_ctc_labels`); a bare word start has no label."""
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            return piece  # byte-fallback pieces are labelled as they are
        out = unicodedata.normalize("NFKC", piece).casefold()
        return "" if out == WORD_START else out

    align = json.loads((model_dir / "alignment_tokenizer" / "tokenizer.json").read_text())["model"]["vocab"]

    def ctc_vocabulary(tok, _P):
        """The shipped alignment vocabulary IS the head's label set (label = id, blank = the
        bare word start). Ids with no piece (the processor never tokenizes to them) get
        placeholders so the label space keeps its size."""
        blank = align[WORD_START]
        by_id = {i: p for p, i in align.items() if i != blank}
        if set(by_id) - set(range(blank)):
            raise ValueError("alignment vocabulary has ids past the blank")
        return {by_id.get(i, f"<unused_label_{i}>"): i for i in range(blank)}

    P.SPM_WORD_START = WORD_START
    P.CTC_UNKNOWN_PIECE = "<unk>"
    P.TRANSCRIPT_MODES = ("verbatim", "clean")
    P._normalize_ctc_piece = normalize_ctc_piece

    sys.path.insert(0, str(ref))
    spec = importlib.util.spec_from_file_location("convert_cohere_v2", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    align_model = json.loads((model_dir / "alignment_tokenizer" / "tokenizer.json").read_text())["model"]
    n_ids = max(align_model["vocab"].values()) + 1
    align_tokens = [f"<unused_label_{i}>" for i in range(n_ids)]
    for piece, i in align_model["vocab"].items():
        align_tokens[i] = piece
    align_merges = []
    for m in align_model["merges"]:
        left, right = m if isinstance(m, list) else m.split(" ", 1)
        if " " in left or " " in right:
            sys.exit(f"alignment merge {m!r} contains a space")
        align_merges.append(f"{left} {right}")

    write_bulk = mod.write_bulk_kvs

    def write_bulk_with_alignment(writer, tk):
        write_bulk(writer, tk)
        # The word timestamp head's tokenizer: encoding a word with it gives the CTC labels.
        writer.add_array("stt.cohere_v2.ctc.align.tokens", align_tokens)
        writer.add_array("stt.cohere_v2.ctc.align.merges", align_merges)

    mod.write_bulk_kvs = write_bulk_with_alignment
    mod.ctc_vocabulary = ctc_vocabulary
    mod.check_alignment_tokenizer = lambda *_: None  # the vocabulary now comes from that file
    raise SystemExit(mod.main([str(script)] + args))


if __name__ == "__main__":
    main()
