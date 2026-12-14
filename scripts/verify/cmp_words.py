"""cmp_words.py BIN GGUF ORACLE.json CLIP NSEG [LANG]: word timings, ours vs HF."""
import json
import re
import subprocess
import sys

bin_, gguf, oracle_path, clip, nseg = sys.argv[1:6]
lang = sys.argv[6:] and ["-l", sys.argv[6]] or []
ref = json.load(open(oracle_path))[clip.rsplit("/", 1)[-1][:-4]]
p = subprocess.run([bin_, "asr", "--cpu", "--words", "-m", gguf, clip, *lang], capture_output=True, text=True)
rows = []
for l in p.stderr.splitlines():
    m = re.match(r"^\s*\[(\d+\.\d+) → (\d+\.\d+)\] (.*)$", l)
    if m:
        rows.append((m.group(3), float(m.group(1)), float(m.group(2))))
rows = rows[int(nseg):]
print("ours", len(rows), "ref", len(ref))
n = min(len(rows), len(ref))
worst = 0.0
bad = 0
for (t1, s1, e1), (t2, s2, e2) in zip(rows[:n], ref[:n]):
    d = max(abs(s1 - s2), abs(e1 - e2))
    worst = max(worst, d)
    if t1 != t2 or d > 0.011:
        bad += 1
        if bad <= 8:
            print(f"  {t1!r} {s1:.2f}-{e1:.2f}   ref {t2!r} {s2:.2f}-{e2:.2f}")
print(f"compared {n}, mismatching {bad}, worst abs diff {worst:.3f}s")
