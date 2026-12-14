"""cmp.py BIN GGUF ORACLE.json CLIP... [-- extra args]: run our CLI per clip and compare with the oracle text."""
import json
import re
import subprocess
import sys
import time
import unicodedata

bin_, gguf, oracle_path, *rest = sys.argv[1:]
extra = []
if "--" in rest:
    i = rest.index("--")
    rest, extra = rest[:i], rest[i + 1:]
oracle = {k: re.sub(r"^language \S+(?: \S+)?<asr_text>", "", v) for k, v in json.load(open(oracle_path)).items()}


def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


for c in rest:
    name = c.rsplit("/", 1)[-1][:-4]
    t = time.time()
    p = subprocess.run([bin_, "asr", "-m", gguf, c, *extra], capture_output=True, text=True, timeout=1500)
    dt = time.time() - t
    text = " ".join(l.strip() for l in p.stdout.splitlines() if l.strip())
    ref = oracle.get(name)
    if ref is None:
        print(name, "NO ORACLE", f"{dt:.1f}s", text[:200])
        continue
    exact = text.split() == ref.split()
    ok = norm(text) == norm(ref)
    print(f"{name:14s} {('EXACT' if exact else 'MATCH') if ok else 'DIFF ':5s} wer={wer(norm(ref), norm(text)):.3f} {dt:6.1f}s")
    if not ok:
        print("   ref:", ref[:300])
        print("   our:", text[:300])
    if p.returncode != 0:
        print("   rc", p.returncode, p.stderr[-300:])
