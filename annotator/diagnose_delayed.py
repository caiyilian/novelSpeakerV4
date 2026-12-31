"""Diagnose the "delayed coreference" error class.

A recurring failure: the speaker's *name* appears several paragraphs after the
quote, so the model labels it with whoever is locally visible (村民/哈吉/男子).
Here we quantify how often the gold label's own name is absent from the ±N line
window around the quote — if that number is large, the fix must be a mechanism
(candidate verification / lookahead), not a prompt tweak.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as DATA_ROOT, build_records, read_lines  # noqa: E402

WINDOWS = (8, 20, 40)


def load_pred(tag: str, vol: int) -> dict[int, str]:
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
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    vols = [int(x) for x in sys.argv[2:]] or [1, 2, 3, 4, 5]
    totals = Counter()
    for v in vols:
        lines = read_lines(DATA_ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = build_records(v)
        gold = {}
        for line in (DATA_ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        pred = load_pred(tag, v)
        for r in recs:
            d = r["d"]
            g = gold.get(d)
            p = pred.get(d)
            if not g or not p or p == g or g == "无人称引语":
                continue
            totals["wrong"] += 1
            for w in WINDOWS:
                lo, hi = max(1, r["line"] - w), min(len(lines), r["line"] + w)
                window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
                if g in window:
                    totals[f"name_in_{w}"] += 1
                else:
                    totals[f"name_out_{w}"] += 1
    wrong = totals["wrong"] or 1
    print(f"run={tag} 错误条数={totals['wrong']}")
    for w in WINDOWS:
        inside = totals[f"name_in_{w}"]
        print(f"  ±{w:>2} 行内出现答案名字: {inside:4d} ({100*inside/wrong:.1f}%)"
              f"   不在窗口内: {totals[f'name_out_{w}']:4d}"
              f" ({100*totals[f'name_out_{w}']/wrong:.1f}%)")


if __name__ == "__main__":
    main()
