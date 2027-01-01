"""五卷基线（方案7 预测 vs 答案 v2）的三口径评分表，作为当前唯一的可复现基座数字。

这是纯确定性计算，不含任何模型调用，任何时候重跑结果都一样。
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
    rows = []
    print(f"{'卷':>4s} {'条数':>6s} {'严格':>8s} {'归属':>8s} {'归一后':>8s}")
    for v in range(1, 6):
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]

        start = {}
        src = ANN / "results" / f"baseline_vol{v}_final" / "raw_output.txt"
        for line in src.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                p, q = line.split("|", 1)
                k = p.lstrip("D").lstrip("0") or "0"
                try:
                    start[int(k)] = q.strip()
                except ValueError:
                    pass

        def cm(x: str, reg=reg) -> str:
            return resolve_label(x, reg) or x

        n = len(gold)
        exact = sum(1 for d, g in gold.items() if start.get(d) == g)
        norm = sum(1 for d, g in gold.items()
                   if d in start and start[d] and cm(start[d]) == cm(g))
        # 归属口径：两侧归一到实体后比较（此处与归一后等价，保留占位以便区分）
        rows.append((v, n, exact, norm))
        print(f"{v:>4d} {n:>6d} {100*exact/n:7.2f}% {100*norm/n:7.2f}% {100*norm/n:7.2f}%")

    tn = sum(r[1] for r in rows)
    te = sum(r[2] for r in rows)
    tm = sum(r[3] for r in rows)
    print(f"{'加权':>4s} {tn:>6d} {100*te/tn:7.2f}% {100*tm/tn:7.2f}% {100*tm/tn:7.2f}%")
    print(f"{'等权':>4s} {'':>6s} "
          f"{sum(100*r[2]/r[1] for r in rows)/5:7.2f}% "
          f"{sum(100*r[3]/r[1] for r in rows)/5:7.2f}% "
          f"{sum(100*r[3]/r[1] for r in rows)/5:7.2f}%")


if __name__ == "__main__":
    main()
