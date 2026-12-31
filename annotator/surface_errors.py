"""What surface forms remain unnormalized? (strict-error breakdown)"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import ROOT  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "final"
pairs = collections.Counter()
for v in range(1, 6):
    gold = {}
    for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    for line in (ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        a, b = line.split("|", 1)
        try:
            d = int(a.lstrip("D"))
        except ValueError:
            continue
        g = gold.get(d)
        if not g or b.strip() == g:
            continue
        pairs[(b.strip(), g)] += 1

print(f"严格错 {sum(pairs.values())}")
for (p, g), n in pairs.most_common(20):
    print(f"{n:4d}  {p} → {g}")
