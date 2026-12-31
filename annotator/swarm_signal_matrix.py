"""Reliability of each three-way signal combination (vol-level)."""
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

    def ok(a: str, b: str) -> bool:
        return canon(a) == canon(b)

    def load(tag):
        return {r["d"]: r for r in json.loads(
            (WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))}

    W, C, B = load("swarm2"), load("cand1"), load("wb_full")
    groups, hits = Counter(), Counter()
    for d in W:
        base = W[d]["base"]
        w, c, b = canon(W[d]["winner"]), canon(C[d]["winner"]), canon(B[d]["winner"])
        wv = max(W[d]["votes"].values()) if W[d]["votes"] else 0
        key = (f"W{'strong' if wv >= 5 else 'weak'}",
               "C==W" if c == w else "C!=W",
               "B==C" if b == c else "B!=C",
               "C==base" if c == canon(base) else "C!=base")
        groups[key] += 1
        hits[key] += ok(c, gold[d])
    print(f"vol{vol}: 以候选版(C)的结论为参照，看它在各组合下的可靠性")
    for k, v in groups.most_common():
        print(f"  {k}  n={v:3d}  C正确 {hits[k]:3d} ({100*hits[k]/v:.0f}%)")


if __name__ == "__main__":
    main()
