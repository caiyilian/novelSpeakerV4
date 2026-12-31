"""What does the windowed swarm (strong consensus) alone buy? And with C agreement?"""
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

    sel = [d for d in W if max(W[d]["votes"].values()) >= 5
           and canon(W[d]["winner"]) != canon(W[d]["base"])]
    print(f"强共识且改基线: {len(sel)} 条")
    print(f"  采用 W 后正确 {sum(1 for d in sel if ok(W[d]['winner'], gold[d]))}"
          f"  基线本来正确 {sum(1 for d in sel if ok(W[d]['base'], gold[d]))}")
    sel2 = [d for d in sel if canon(C[d]["winner"]) == canon(W[d]["winner"])]
    print(f"  其中 C 也同意: {len(sel2)} 条, 正确 "
          f"{sum(1 for d in sel2 if ok(W[d]['winner'], gold[d]))}")
    sel3 = [d for d in sel if canon(C[d]["winner"]) != canon(W[d]["winner"])]
    print(f"  C 不同意: {len(sel3)} 条, W 正确 "
          f"{sum(1 for d in sel3 if ok(W[d]['winner'], gold[d]))}, "
          f"基线正确 {sum(1 for d in sel3 if ok(W[d]['base'], gold[d]))}, "
          f"C 正确 {sum(1 for d in sel3 if ok(C[d]['winner'], gold[d]))}")


if __name__ == "__main__":
    main()
