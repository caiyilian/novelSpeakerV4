"""Does the baseline already satisfy strict alternation? If so, there is nothing
to repair — and any repair pass will only damage it.

For each dialogue run, compute:
  * run length
  * number of adjacent pairs where the label changes
  * whether the run is a clean 2-speaker alternation
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines, ROOT  # noqa: E402
sys.path.insert(0, str(ANN))
import alternation_pass as ap  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    for v in range(1, 6):
        lines = read_lines(ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = build_records(v)
        base = {}
        for line in (ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt").read_text(
                encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    base[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        runs = ap.build_runs(lines, recs)
        multi = [r for r in runs if len(r) >= 4]
        clean = 0
        broken = 0
        skipped_np = 0
        for run in multi:
            labels = [base.get(d, "") for d in run]
            if "无人称引语" in labels or any(not x for x in labels):
                skipped_np += 1
                continue
            if len(set(labels)) > 2:
                continue
            if ap.alternation(labels) == len(labels) - 1:
                clean += 1
            else:
                broken += 1
        print(f"vol{v}: runs={len(runs)} (len>=4: {len(multi)}) "
              f"严格交替={clean} 断裂={broken} 含无人称跳过={skipped_np}")


if __name__ == "__main__":
    main()
