"""分析 B 阶段在真实错误起点上的表现（修正 vs 破坏）。"""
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
    tag = sys.argv[2] if len(sys.argv) > 2 else "vol4-bc"
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    p = WORK / "inline" / f"vol{vol}_{tag}_B.txt"
    if not p.exists():
        print("缺", p)
        return
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[0].upper().startswith("D"):
            try:
                rows.append((int(parts[0][1:]), parts[1]))
            except ValueError:
                pass
    same = [d for d, lab in rows if canon(lab) == canon(start.get(d, ""))]
    diff = [(d, lab) for d, lab in rows if canon(lab) != canon(start.get(d, ""))]
    fix = [d for d, lab in diff if canon(lab) == canon(gold[d])]
    brk = [d for d, lab in diff if canon(start.get(d, "")) == canon(gold[d])]
    print(f"vol{vol} B 举报 {len(rows)}：同意起点 {len(same)}，反对 {len(diff)}")
    print(f"  反对中：修正 {len(fix)} / 破坏 {len(brk)} / 双方都错 {len(diff)-len(fix)-len(brk)}")
    for d, lab in diff[:10]:
        print(f"   D{d} 起点={start.get(d)} B={lab} gold={gold[d]}")


if __name__ == "__main__":
    main()
