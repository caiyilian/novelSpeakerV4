"""诊断：B+C 在真实错误起点上没有生效，为什么？

现象（卷4，起点 = 方案7 预测 1488/1561）：
  B 质疑 102 条，C 成立 93 条，采纳 92 条，但分数**一点没变**（1488 → 1488）。

说明：①采纳的 92 条里修正数与破坏数恰好抵消，或 ②采纳的标签与起点相同。
本脚本逐条核对这 92 条，看它们的实际效果。
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"


def main() -> None:
    vol = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    flow = sys.argv[2] if len(sys.argv) > 2 else "bc"

    final_after = json.loads((WORK / "inline" / f"vol{vol}_flow_{flow}.json").read_text(
        encoding="utf-8"))
    start = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))

    def canon(x):
        return resolve_label(x, reg) or x

    changed = [int(k) for k, v in final_after.items() if start.get(int(k)) != v]
    print(f"vol{vol} flow={flow}: 采纳改动 {len(changed)} 条")
    fix = [d for d in changed if canon(final_after[str(d)]) == canon(gold[d])
           and canon(start[d]) != canon(gold[d])]
    brk = [d for d in changed if canon(final_after[str(d)]) != canon(gold[d])
           and canon(start[d]) == canon(gold[d])]
    same = [d for d in changed if canon(start[d]) == canon(gold[d])
            and canon(final_after[str(d)]) == canon(gold[d])]
    print(f"  修正 {len(fix)} / 破坏 {len(brk)} / 只是写法变化 {len(same)}")
    for d in (fix[:6] + brk[:6]):
        print(f"   D{d} {start[d]} → {final_after[str(d)]} (gold={gold[d]})")


if __name__ == "__main__":
    main()
