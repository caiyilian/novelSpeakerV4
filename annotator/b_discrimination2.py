"""B 的判别力：在"A 改错的条目"上它反对吗？（ir2 数据）"""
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
    tag = sys.argv[2] if len(sys.argv) > 2 else "ir2"
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def dm(x):
        return resolve_label(x, reg) or x

    a = json.loads((WORK / "inline" / f"vol{vol}_{tag}_A.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    b = {}
    for line in (WORK / "inline" / f"vol{vol}_{tag}_B.txt").read_text(
            encoding="utf-8").splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) >= 2 and p[0].upper().startswith("D"):
            try:
                b[int(p[0][1:])] = p[1]
            except ValueError:
                pass

    wrong = [d for d in gold if dm(a.get(str(d), gold[d])) != dm(gold[d])]
    right = [d for d in gold if dm(a.get(str(d), gold[d])) == dm(gold[d])]
    opp_w = [d for d in wrong if d in b and dm(b[d]) != dm(a[str(d)])]
    opp_r = [d for d in right if d in b and dm(b[d]) != dm(a.get(str(d), gold[d]))]
    print(f"vol{vol} {tag}: A 改错 {len(wrong)}，B 对其中 {len(opp_w)} 反对 "
          f"({100*len(opp_w)/max(len(wrong),1):.1f}%)")
    print(f"           A 改对/未动 {len(right)}，B 对其中 {len(opp_r)} 反对 "
          f"({100*len(opp_r)/max(len(right),1):.1f}%)")
    # 反对后是否改对
    fixed = [d for d in opp_w if dm(b[d]) == dm(gold[d])]
    print(f"           B 反对的 {len(opp_w)} 条里，改成正确答案 {len(fixed)} 条")


if __name__ == "__main__":
    main()
