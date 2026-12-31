"""How reliable is the swarm by consensus strength? (6/6 vs 4/6 …)"""
from __future__ import annotations

import collections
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
    tag = sys.argv[2] if len(sys.argv) > 2 else "swarm1"
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    rows = json.loads((WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))

    def ok(a: str, b: str) -> bool:
        return (resolve_label(a, reg) or a) == (resolve_label(b, reg) or b)

    buckets = collections.defaultdict(lambda: [0, 0, 0])  # n, swarm_correct, base_correct
    for r in rows:
        top = max(r["votes"].values()) if r["votes"] else 0
        key = f"{top}/{r['n']}"
        b = buckets[key]
        b[0] += 1
        b[1] += ok(r["winner"], gold[r["d"]])
        b[2] += ok(r["base"], gold[r["d"]])
    print(f"vol{vol} {tag}: 按共识强度")
    for k in sorted(buckets, key=lambda x: -(int(x.split("/")[0]) / max(int(x.split("/")[1]), 1))):
        n, sc, bc = buckets[k]
        print(f"  {k:>6}: {n:3d} 条 | 蜂群对 {sc:3d} ({100*sc/n:.0f}%) | "
              f"基线对 {bc:3d} ({100*bc/n:.0f}%)")


if __name__ == "__main__":
    main()
