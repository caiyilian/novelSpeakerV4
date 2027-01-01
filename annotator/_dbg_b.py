"""调试：B 阶段举报的条目，是否真的与起点不同？

B+C 在卷4 上"采纳 92 条但分数不变"，需要看 B 到底举报了什么。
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
    out = WORK / "inline"
    # B/C 的候选文件名（inline_experiment 里 tag 是 vol4-vol4-bc，保存路径由 irv.run 决定）
    cands = sorted(out.glob(f"vol{vol}_*{flow}*B*.txt"))
    print("候选 B 文件:", [c.name for c in cands])
    if not cands:
        return
    b = cands[-1].read_text(encoding="utf-8")
    start = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, bb = line.split("|", 1)
            try:
                start[int(a.lstrip("D"))] = bb.strip()
            except ValueError:
                pass
    reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))

    def canon(x):
        return resolve_label(x, reg) or x

    rows = []
    for line in b.splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) < 2 or not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        rows.append((d, parts[1]))
    same = [d for d, lab in rows if canon(lab) == canon(start.get(d, ""))]
    diff = [(d, lab) for d, lab in rows if canon(lab) != canon(start.get(d, ""))]
    print(f"B 举报 {len(rows)} 条：与起点相同 {len(same)}，不同 {len(diff)}")
    for d, lab in diff[:10]:
        print(f"  D{d} 起点={start.get(d)} B建议={lab}")


if __name__ == "__main__":
    main()
