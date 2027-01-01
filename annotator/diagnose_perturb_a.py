"""诊断 A 阶段：它到底改了什么？为什么改动没有进入最终结果？

现象：卷4 四轮扰动，A 改动 55/3/5/5 条，B/C 采纳 53/0/38/62 条，
      但最终与起点不同的条目 = 0。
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
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def canon(x):
        return resolve_label(x, reg) or x

    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    for k in range(4):
        p = WORK / "inline" / f"vol{vol}_pert{k}_A.json"
        if not p.exists():
            continue
        a = {int(k2): v for k2, v in json.loads(p.read_text(encoding="utf-8")).items()}
        diff = [d for d in a if canon(a[d]) != canon(start.get(d, ""))]
        print(f"轮{k}: A 改动 {len(diff)} 条")
        for d in diff[:5]:
            print(f"    D{d} {start.get(d)} → {a[d]}")


if __name__ == "__main__":
    main()
