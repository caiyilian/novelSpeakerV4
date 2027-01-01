"""为什么"纯 ABC"里 B/C 采纳后分数一点不动？逐卷核对。

现象：
  vol1 采纳 0 / vol2 采纳 56 但分数不变 / vol3 采纳 0 / vol4 采纳 48 → +1.61pp / vol5 采纳 117 但不变

怀疑：采纳的标签与 A 输出相同（B 建议 = A 已有），或修正与破坏抵消。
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


def read_pipe(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[0].upper().startswith("D"):
            try:
                out[int(parts[0][1:])] = parts[1:]
            except ValueError:
                continue
    return out


def main() -> None:
    vols = [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 5]
    for vol in vols:
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

        def cm(x):
            return resolve_label(x, reg) or x

        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}
        a = {int(k): v for k, v in json.loads(
            (WORK / "inline" / f"vol{vol}_pureabc_A.json").read_text(
                encoding="utf-8")).items()}
        b = read_pipe(WORK / "inline" / f"vol{vol}_vol{vol}-pureabc_B.txt")
        c = read_pipe(WORK / "inline" / f"vol{vol}_vol{vol}-pureabc_C.txt")
        acc = {}
        for d, parts in c.items():
            if parts[0] != "成立":
                continue
            lab = parts[1] if len(parts) > 1 else ""
            bl = b.get(d, [""])[0]
            if not lab or len(lab) > 12:
                lab = bl
            if lab and bl in ("", lab):
                acc[d] = lab
        same = [d for d, lab in acc.items() if cm(lab) == cm(a.get(d, ""))]
        diff = {d: lab for d, lab in acc.items() if cm(lab) != cm(a.get(d, ""))}
        fix = [d for d, lab in diff.items() if cm(a.get(d, "")) != cm(gold[d])
               and cm(lab) == cm(gold[d])]
        brk = [d for d, lab in diff.items() if cm(a.get(d, "")) == cm(gold[d])
               and cm(lab) != cm(gold[d])]
        print(f"vol{vol}: B 举报 {len(b)}，C 成立 {sum(1 for p in c.values() if p[0]=='成立')}，"
              f"采纳 {len(acc)}")
        print(f"   其中与 A 相同 {len(same)}，不同 {len(diff)}（修正 +{len(fix)} 破坏 -{len(brk)}）")


if __name__ == "__main__":
    main()
