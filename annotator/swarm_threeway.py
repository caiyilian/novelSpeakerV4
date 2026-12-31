"""Three-way consensus check: P (pantry) & W (window) & C (candidate-set)."""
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


def main() -> None:
    vol = int(sys.argv[1])
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    def load(tag):
        return {r["d"]: r for r in json.loads(
            (WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))}

    P, W, C = load("pan1"), load("swarm2"), load("cand1")
    stats = Counter()
    hits = Counter()
    for d in P:
        if d not in W:
            continue
        p, w = canon(P[d]["winner"]), canon(W[d]["winner"])
        c = canon(C[d]["winner"]) if d in C else ""
        base = canon(P[d]["base"])
        wv = max(W[d]["votes"].values()) if W[d]["votes"] else 0
        agree2 = p == w
        agree3 = agree2 and c == w
        changed = p != base
        key = f"{'P=W' if agree2 else 'P!=W'}{'/C=W' if agree3 else ''}" \
              f"{'·改基线' if changed else '·同基线'}{'·W强' if wv >= 5 else '·W弱'}"
        stats[key] += 1
        hits[key] += canon(gold[d]) == p
    print(f"vol{vol}: 以 P（分层版）的结论为准")
    for k, v in stats.most_common():
        print(f"  {k:<28} n={v:3d} 正确 {hits[k]:3d} ({100*hits[k]/v:.0f}%)")


if __name__ == "__main__":
    main()
