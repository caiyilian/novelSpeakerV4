"""Verify per-volume attribution-error counts after the global-table change."""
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
for v in range(1, 6):
    reg = json.loads((ROOT / f"work/vol{v}/registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    c = collections.Counter()
    strict = 0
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
        strict += 1
        rp = resolve_label(b.strip(), reg)
        rg = resolve_label(g, reg)
        if (rp or b.strip()) != (rg or g):
            c[(b.strip(), g, rp, rg)] += 1
    print(f"vol{v}: 严格错 {strict:4d} → 归属错 {sum(c.values()):4d}")
    for k, n in c.most_common(3):
        print(f"    {n:3d} {k}")
