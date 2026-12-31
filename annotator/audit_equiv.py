"""Audit the strict vs attribution gap: are the 'same entity' pairs legitimate?"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "final"
counts = collections.Counter()
for v in range(1, 6):
    reg = json.loads((ROOT / f"work/vol{v}/registry.json").read_text(encoding="utf-8"))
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
        p = b.strip()
        if not g or p == g:
            continue
        rp, rg = resolve_label(p, reg), resolve_label(g, reg)
        if rp == rg and rp is not None:
            counts[(p, g, v)] += 1

print(f"严格错但归属判对的组合（tag={tag}）：")
agg = collections.Counter()
for (p, g, v), n in counts.items():
    agg[(p, g)] += n
for (p, g), n in agg.most_common(15):
    vols = sorted({v for (pp, gg, v) in counts if (pp, gg) == (p, g)})
    print(f"  {n:4d}  {p} → {g}   (vols={vols})")
print(f"合计 {sum(agg.values())} 条")
