"""低置信信号的判别力：低置信集合 vs 实际错误集合的交集。"""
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
    tag = sys.argv[2] if len(sys.argv) > 2 else "conf1"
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
    data = json.loads((WORK / "inline" / f"vol{vol}_{tag}_A.json").read_text(encoding="utf-8"))
    low = {int(k): v for k, v in data["low"].items()}
    wrong = {d for d in gold if cm(start.get(d, "")) != cm(gold[d])}
    inter = set(low) & wrong
    print(f"vol{vol}: 低置信 {len(low)}，实际错误 {len(wrong)}")
    print(f"  交集 {len(inter)}（低置信里真错的比例 {100*len(inter)/max(len(low),1):.1f}%）")
    print(f"  错误但没被标低置信 {len(wrong - set(low))} 条 ← 漏掉的真错误")
    # 按置信度档看精确率
    for lvl in (1, 2):
        s = {d for d, v in low.items() if v == lvl}
        hit = s & wrong
        print(f"  置信度 {lvl}: {len(s)} 条，其中真错 {len(hit)} "
              f"（精确率 {100*len(hit)/max(len(s),1):.1f}%）")
    # 低置信 1 档是否值得单独送 B
    s1 = {d for d, v in low.items() if v == 1}
    print(f"  仅取置信度 1 的 {len(s1)} 条：真错 {len(s1 & wrong)}，"
          f"召回 {100*len(s1 & wrong)/max(len(wrong),1):.1f}%")


if __name__ == "__main__":
    main()
