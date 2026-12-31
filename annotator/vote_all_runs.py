"""Majority vote over the 8 existing full-volume runs (free ensemble probe)."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"
RUNS = ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"]


def main() -> None:
    total = correct = 0
    per_vol = {}
    for v in range(1, 6):
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        runs = {}
        for t in RUNS:
            path = ANN / "results" / f"baseline_vol{v}_{t}" / "raw_output.txt"
            if not path.exists():
                continue
            d = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                if "|" in line:
                    a, b = line.split("|", 1)
                    try:
                        d[int(a.lstrip("D"))] = b.strip()
                    except ValueError:
                        pass
            runs[t] = d
        ok = n = 0
        for d, g in gold.items():
            labels = [resolve_label(r[d], reg) or r[d] for r in runs.values() if r.get(d)]
            if not labels:
                continue
            n += 1
            cnt = Counter(labels)
            top, freq = cnt.most_common(1)[0]
            gc = resolve_label(g, reg) or g
            if cnt.get(gc, 0) == freq:
                ok += 1
        per_vol[v] = (ok, n)
        total += n
        correct += ok
        print(f"vol{v}: 多数投票 {ok}/{n} = {100*ok/n:.2f}%  (runs={len(runs)})")
    print(f"\n合计 {correct}/{total} = {100*correct/total:.2f}%")


if __name__ == "__main__":
    main()
