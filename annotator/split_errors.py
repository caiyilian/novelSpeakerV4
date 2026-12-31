"""Split strict errors into (a) pure wording and (b) genuine attribution errors."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    strict = attribution = 0
    per_vol = {}
    pairs = Counter()
    for v in range(1, 6):
        reg = json.loads((ROOT / f"work/vol{v}/registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        pred = {}
        path = ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    pred[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        s = a = 0
        for d, g in gold.items():
            p = pred.get(d)
            if not p or p == g:
                continue
            s += 1
            if (resolve_label(p, reg) or p) != (resolve_label(g, reg) or g):
                a += 1
                pairs[(resolve_label(p, reg) or p, resolve_label(g, reg) or g)] += 1
        per_vol[v] = (s, a)
        strict += s
        attribution += a
    print(f"run={tag}")
    print(f"严格口径错 {strict} 条 | 其中真正的归属错 {attribution} 条 "
          f"({100*attribution/max(strict,1):.1f}%) | 纯写法差异 {strict-attribution} 条")
    for v, (s, a) in per_vol.items():
        print(f"  vol{v}: 严格错 {s:4d} → 归属错 {a:4d}  (写法 {s-a:4d})")
    print("\n最常见的归属错（预测 → 答案）：")
    for (p, g), n in pairs.most_common(15):
        print(f"  {n:4d}  {p} → {g}")


if __name__ == "__main__":
    main()
