"""Disagreement analysis: where does the swarm actually have room to improve?

Before spending compute on a swarm, quantify the *upper bound* of any ensemble:

  * how many of the 243 residual errors are already "disagreement rows"?
    (rows where at least two independent runs disagree — the swarm can only
    work on these; the rest are consensus-and-wrong)
  * among the consensus-and-wrong rows, is the gold label at least *present*
    in some run (recoverable) or absent everywhere (needs a new signal)?
"""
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

# every full-volume run we have for the best scheme
RUNS = {
    1: ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"],
    2: ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"],
    3: ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"],
    4: ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"],
    5: ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"],
}


def load(tag: str, vol: int) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    tot = Counter()
    for v in range(1, 6):
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        runs = {t: load(t, v) for t in RUNS[v]}
        runs = {t: r for t, r in runs.items() if r}
        base = runs.get("final", {})

        residual = []
        for d, p in base.items():
            g = gold.get(d)
            if not g or not p:
                continue
            if (resolve_label(p, reg) or p) == (resolve_label(g, reg) or g):
                continue
            residual.append(d)

        dis, present, absent = 0, 0, 0
        for d in residual:
            labels = {(resolve_label(r[d], reg) or r[d]) for r in runs.values() if r.get(d)}
            g = resolve_label(gold[d], reg) or gold[d]
            if len(labels) > 1:
                dis += 1
            if g in labels:
                present += 1
            else:
                absent += 1
        print(f"vol{v}: 残余 {len(residual)} | 运行间有分歧 {dis} | "
              f"gold 在候选集 {present} | gold 从未出现 {absent}  (runs={len(runs)})")
        tot["residual"] += len(residual)
        tot["dis"] += dis
        tot["present"] += present
        tot["absent"] += absent

    print(f"\n合计：残余 {tot['residual']}，其中")
    print(f"  两个以上 run 有分歧（蜂群有工作空间）: {tot['dis']}")
    print(f"  gold 出现在至少一个 run 里（可投票救回）: {tot['present']} "
          f"({100*tot['present']/max(tot['residual'],1):.0f}%)")
    print(f"  gold 从未被任何 run 产出（需要新信号）: {tot['absent']}")


if __name__ == "__main__":
    main()
