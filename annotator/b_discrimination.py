"""B 阶段为什么会"同意起点"？——统计它在起点正确/错误两组的判别力。

如果 B 对起点错误的条目也说"对"，说明它没在判对错，而是在**顺着已有标注走**。
本脚本量化：起点正确组 vs 起点错误组，B 的"反对率"分别是多少。
"""
from __future__ import annotations

import glob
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
    vols = [int(x) for x in sys.argv[1:]] or [4]
    for vol in vols:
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
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}

        def canon(x):
            return resolve_label(x, reg) or x

        files = sorted(glob.glob(str(WORK / "inline" / f"vol{vol}_*bc*B.txt")))
        if not files:
            print(f"vol{vol}: 没有 B 输出")
            continue
        rows = []
        for line in pathlib.Path(files[0]).read_text(encoding="utf-8").splitlines():
            parts = [x.strip() for x in line.split("|")]
            if len(parts) >= 2 and parts[0].upper().startswith("D"):
                try:
                    rows.append((int(parts[0][1:]), parts[1]))
                except ValueError:
                    pass
        reported = {d: lab for d, lab in rows}
        # 分组
        wrong_ids = [d for d in start if canon(start[d]) != canon(gold[d])]
        right_ids = [d for d in start if canon(start[d]) == canon(gold[d])]
        w_rep = [d for d in wrong_ids if d in reported and canon(reported[d]) != canon(start[d])]
        r_rep = [d for d in right_ids if d in reported and canon(reported[d]) != canon(start[d])]
        print(f"vol{vol}: 起点错 {len(wrong_ids)} 条 → B 反对 {len(w_rep)} "
              f"({100*len(w_rep)/max(len(wrong_ids),1):.1f}%)")
        print(f"        起点对 {len(right_ids)} 条 → B 反对 {len(r_rep)} "
              f"({100*len(r_rep)/max(len(right_ids),1):.1f}%)")
        print(f"        B 总举报 {len(rows)} 条")


if __name__ == "__main__":
    main()
