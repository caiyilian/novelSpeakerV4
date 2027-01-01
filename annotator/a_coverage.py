"""A 阶段对"起点真实错误"的覆盖率：多轮扰动是否触及了错误条目？"""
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
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def cm(x):
        return resolve_label(x, reg) or x

    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    wrong = [d for d in gold if cm(start.get(d, "")) != cm(gold[d])]
    print(f"vol{vol}: 起点错误 {len(wrong)} 条")
    touched = set()
    for k in range(rounds):
        p = WORK / "inline" / f"vol{vol}_pert{k}_A.json"
        if not p.exists():
            continue
        a = {int(x): y for x, y in json.loads(p.read_text(encoding="utf-8")).items()}
        ch = [d for d in wrong if d in a and cm(a[d]) != cm(start.get(d, ""))]
        touched |= set(ch)
        print(f"  轮{k}: A 改动 {sum(1 for d in a if cm(a[d]) != cm(start.get(d,'')))} 条，"
              f"其中属于真错误 {len(ch)} 条")
    print(f"四轮合计触及真错误 {len(touched)}/{len(wrong)} "
          f"({100*len(touched)/max(len(wrong),1):.1f}%)")


if __name__ == "__main__":
    main()
