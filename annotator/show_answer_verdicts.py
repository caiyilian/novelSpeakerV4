"""把"疑似答案错误"的终审结论逐条回原文复核（我亲自看）。

第三方模型判 48/55 条"答案错"，这个比例高得可疑——必须先排除它被
"多数人这么说"带偏的可能。本脚本把每条附 ±6 行原文打印出来，逐条核对。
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
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    cache = {}
    for v in verdicts:
        vol, d = v["vol"], v["d"]
        if only and str(d) not in only:
            continue
        if vol not in cache:
            lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
            recs = {r["d"]: r for r in build_records(vol)}
            cache[vol] = (lines, recs)
        lines, recs = cache[vol]
        r = recs[d]
        ln = r["line"]
        print("=" * 74)
        print(f"vol{vol} D{d} L{ln}  答案={v['answer']}  共识={v['consensus']} "
              f"({v['n']}/{v['total']})  终审={v['verdict']} {v.get('suggest','')}")
        print(f"  引语：{r['quote']}")
        for k in range(max(1, ln - 6), min(len(lines), ln + 6) + 1):
            print(("  >>" if k == ln else "    ") + f"L{k} {lines[k-1][:100]}")


if __name__ == "__main__":
    main()
