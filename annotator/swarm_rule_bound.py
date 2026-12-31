"""Upper bound of the "C == W" adoption rule, split by window consensus."""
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

    W = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_swarm2.json").read_text(encoding="utf-8"))}
    C = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_cand1.json").read_text(encoding="utf-8"))}

    buckets = {"C==W 且W强共识": [], "C==W 且W弱共识": [],
               "C!=W 且W强共识": [], "C!=W 且W弱共识": []}
    for d in W:
        wv = max(W[d]["votes"].values()) if W[d]["votes"] else 0
        same = canon(W[d]["winner"]) == canon(C[d]["winner"])
        diff_base = canon(W[d]["winner"]) != canon(W[d]["base"])
        key = ("C==W " if same else "C!=W ") + ("且W强共识" if wv >= 5 else "且W弱共识")
        buckets[key].append((d, diff_base))
    for k, rows in buckets.items():
        adv = [d for d, db in rows if db]
        print(f"{k:<16} n={len(rows):3d}  与基线不同 {len(adv):3d}  "
              f"其中 W 正确 {sum(1 for d in adv if ok(W[d]['winner'], gold[d])):3d}  "
              f"/ 基线正确 {sum(1 for d in adv if ok(W[d]['base'], gold[d])):3d}")


if __name__ == "__main__":
    main()
