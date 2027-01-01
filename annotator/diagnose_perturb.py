"""为什么多轮扰动后分数一动不动？逐条核对采纳的 42 条。

预期：这些采纳应该包含"修正"，实际却是 0。要么采纳的标签 = 起点，
要么修正与破坏完全抵消。本脚本给出确切原因。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"


def main() -> None:
    vol = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def canon(x):
        return resolve_label(x, reg) or x

    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    final = json.loads((WORK / "inline" / f"vol{vol}_perturb.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}

    changed = [int(k) for k, v in final.items() if canon(v) != canon(start.get(int(k), ""))]
    fix = [d for d in changed if canon(final[str(d)]) == canon(gold[d])
           and canon(start[d]) != canon(gold[d])]
    brk = [d for d in changed if canon(final[str(d)]) != canon(gold[d])
           and canon(start[d]) == canon(gold[d])]
    print(f"vol{vol}: 最终与起点不同 {len(changed)} 条")
    print(f"  修正 {len(fix)} / 破坏 {len(brk)} / 无效 {len(changed)-len(fix)-len(brk)}")
    for d in changed[:10]:
        print(f"   D{d} {start[d]} → {final[str(d)]} (gold={gold[d]})")

    # 逐轮采纳明细
    for k in range(4):
        p = WORK / "inline" / f"vol{vol}_pert{k}_B.txt"
        if not p.exists():
            continue
        b_rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) >= 2 and parts[0].upper().startswith("D"):
                try:
                    b_rows.append((int(parts[0][1:]), parts[1]))
                except ValueError:
                    pass
        same = sum(1 for d, lab in b_rows if canon(lab) == canon(start.get(d, "")))
        print(f"  轮{k} B 举报 {len(b_rows)}，其中与起点相同 {same}")


if __name__ == "__main__":
    main()
