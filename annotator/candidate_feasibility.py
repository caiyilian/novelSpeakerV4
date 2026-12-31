"""How recoverable are the person->person errors from a short candidate list?

If the correct name is usually among the top-3 speakers of the volume, a
candidate-verification pass (propose 2-3 candidates, then pick by evidence) can
recover those errors; if not, the fix has to be lookahead-based.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    total = 0
    rank_hist = collections.Counter()
    in_top = collections.Counter()
    for v in range(1, 6):
        reg = json.loads((ROOT / f"work/vol{v}/registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        order = [c for c, _ in collections.Counter(gold.values()).most_common()]
        pred = {}
        path = ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    pred[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        for d, g in gold.items():
            p = pred.get(d)
            if not p:
                continue
            gc = resolve_label(g, reg) or g
            pc = resolve_label(p, reg) or p
            if gc == pc or "无人称引语" in (gc, pc):
                continue
            total += 1
            r = order.index(gc) if gc in order else 999
            rank_hist[min(r, 20)] += 1
            for k in (1, 3, 5, 10):
                if r < k:
                    in_top[k] += 1
    print(f"人→人 错误 {total}")
    for k in (1, 3, 5, 10):
        print(f"  正确名字在卷内频率 Top{k} 内: {in_top[k]:4d} "
              f"({100*in_top[k]/max(total,1):.1f}%)")
    print("\n排名分布（截断到 20）：")
    for k in sorted(rank_hist):
        print(f"  #{k:2d}: {rank_hist[k]}")


if __name__ == "__main__":
    main()
