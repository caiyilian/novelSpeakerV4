"""Three-way consensus precision, all volumes (W & C & P agree on a change)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"


def main() -> None:
    tot = hits = 0
    for vol in range(1, 6):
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
            p = WORK / "swarm" / f"vol{vol}_{tag}.json"
            return {r["d"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}

        W, C, P = load("swarm2"), load("cand1"), load("pan1")
        sel = [d for d in P
               if d in W and d in C
               and canon(P[d]["winner"]) == canon(W[d]["winner"]) == canon(C[d]["winner"])
               and canon(P[d]["winner"]) != canon(P[d]["base"])]
        ok = sum(1 for d in sel if canon(P[d]["winner"]) == canon(gold[d]))
        tot += len(sel)
        hits += ok
        print(f"vol{vol}: 三路一致且改基线 {len(sel):3d} 条，正确 {ok:3d} "
              f"({100*ok/max(len(sel),1):.0f}%)")
    print(f"\n合计 {tot} 条，正确 {hits} ({100*hits/max(tot,1):.0f}%)")


if __name__ == "__main__":
    main()
