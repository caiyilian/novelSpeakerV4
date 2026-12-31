"""Majority vote over N runs of the SAME model (self-consistency)."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D  # noqa: E402


def load(vol: int, tag: str) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    vol = int(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    tags = sys.argv[4:]
    reg = json.loads((D / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (D / f"work/vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    preds = {t: load(vol, t) for t in tags}
    singles = []
    for t, pred in preds.items():
        ok = sum(1 for d in range(lo, hi + 1)
                 if gold.get(d) and pred.get(d)
                 and (resolve_label(pred[d], reg) or pred[d]) == gold[d])
        singles.append(ok)
        print(f"{t:<22} {ok}/99 = {100*ok/99:.1f}%")

    vote_ok = 0
    flip = 0
    for d in range(lo, hi + 1):
        labels = []
        for t in tags:
            p = preds[t].get(d)
            if p:
                labels.append(resolve_label(p, reg) or p)
        if not labels or d not in gold:
            continue
        cnt = Counter(labels)
        top, n = cnt.most_common(1)[0]
        if n >= 2:
            chosen = top
        else:
            # 三方分歧：退回第一次运行
            chosen = labels[0]
            flip += 1
        if chosen == gold[d]:
            vote_ok += 1
    print(f"\n多数投票（>=2 票）{vote_ok}/99 = {100*vote_ok/99:.1f}%"
          f"   三方分歧 {flip} 条")
    print(f"单次平均 {sum(singles)/len(singles):.1f}/99 = "
          f"{100*sum(singles)/len(singles)/99:.1f}%")


if __name__ == "__main__":
    main()
