"""Reliability of the layered (pantry) pass, split by model agreement."""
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
    tag = sys.argv[2] if len(sys.argv) > 2 else "pan1"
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

    P = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))}
    groups, hits = Counter(), Counter()
    for d, r in P.items():
        agree = r["n"] >= 2 and len(set(canon(v) for v in (r["votes"] or {}))) == 1
        changed = canon(r["winner"]) != canon(r["base"])
        key = ("两模型一致" if agree else "两模型不一致") + ("·改基线" if changed else "·同基线")
        groups[key] += 1
        hits[key] += ok(r["winner"], gold[d])
    print(f"vol{vol} {tag}:")
    for k, v in groups.most_common():
        print(f"  {k:<16} n={v:3d} 正确 {hits[k]:3d} ({100*hits[k]/v:.0f}%)")
    # 候选名单覆盖率 vs 正确率
    cover = [d for d, r in P.items() if canon(gold[d]) in r["pantry"]]
    print(f"\n候选名单含正确答案: {len(cover)}/{len(P)}"
          f"  其中判定正确 {sum(1 for d in cover if ok(P[d]['winner'], gold[d]))}")


if __name__ == "__main__":
    main()
