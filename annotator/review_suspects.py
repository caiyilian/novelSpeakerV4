"""逐条复核"疑似答案错误"（分批打印，便于我核对）。

用法：python review_suspects.py 1 45 174 ...   # 不给 id 则全部
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"


def main() -> None:
    verdicts = json.loads((WORK / "answer_verdicts.json").read_text(encoding="utf-8"))
    want = {int(x) for x in sys.argv[1:]} if len(sys.argv) > 1 else None
    cache = {}
    for v in verdicts:
        if want is not None and v["d"] not in want:
            continue
        vol, d = v["vol"], v["d"]
        if vol not in cache:
            lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
            recs = {r["d"]: r for r in build_records(vol)}
            cache[vol] = (lines, recs)
        lines, recs = cache[vol]
        r = recs[d]
        ln = r["line"]
        print("=" * 76)
        print(f"vol{vol} D{d} L{ln} | 答案={v['answer']} 共识={v['consensus']} "
              f"({v['n']}/{v['total']}) | 终审={v['verdict']} {v.get('suggest','')}")
        print(f"  {r['quote'][:70]}")
        for k in range(max(1, ln - 4), min(len(lines), ln + 4) + 1):
            print(("  >>" if k == ln else "    ") + f"L{k} {lines[k-1][:96]}")


if __name__ == "__main__":
    main()
