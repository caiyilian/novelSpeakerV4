"""Which meta markers actually fire? Report every distinct matched token.

Run over all five volumes' change log + a random sample of unchanged quotes, so
we can see which markers are doing real work and which merely collide with
ordinary narration (`仿佛…说`).
"""
import json
import re
import sys
from collections import Counter

sys.path.insert(0, ".")
import meta_guard  # noqa: E402
from dataset import ROOT, build_records, read_lines  # noqa: E402

hits = Counter()
examples = {}

for v in range(1, 6):
    path = ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt")
    lines = read_lines(path)
    recs = build_records(v)
    for r in recs:
        quote, line = r["quote"], r["line"]
        body = quote.strip("「」")
        if len(body) > 12:
            continue
        lo, hi = max(1, line - 1), min(len(lines), line + 1)
        window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
        for m in meta_guard.META_RE.finditer(window):
            tok = m.group(0)
            hits[tok] += 1
            examples.setdefault(tok, (v, r["d"], quote, window.replace("\n", " / ")[:90]))

print(f"total quotes scanned: {sum(1 for v in range(1,6) for _ in build_records(v))}")
for tok, n in hits.most_common(30):
    v, d, q, w = examples[tok]
    print(f"{n:5d}  {tok:<6}  vol{v} D{d} {q[:16]}  | {w[:70]}")
