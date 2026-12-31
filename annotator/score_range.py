"""Score a run against answers_v2 for an arbitrary D-range (generic helper)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT  # noqa: E402


def load(tag: str, vol: int) -> dict[int, str]:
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


def score(vol: int, tag: str, lo: int, hi: int) -> tuple[int, int, list]:
    reg = json.loads((ROOT / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (ROOT / f"work/vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    pred = load(tag, vol)
    ok = n = 0
    wrong = []
    for d in range(lo, hi + 1):
        if d not in gold or not pred.get(d):
            continue
        n += 1
        if (resolve_label(pred[d], reg) or pred[d]) == gold[d]:
            ok += 1
        else:
            wrong.append((d, pred[d], gold[d]))
    return ok, n, wrong


if __name__ == "__main__":
    vol = int(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    for tag in sys.argv[4:]:
        ok, n, wrong = score(vol, tag, lo, hi)
        print(f"{tag:<16} {ok}/{n} = {100*ok/max(n,1):.1f}%")
        for w in wrong[:8]:
            print(f"    D{w[0]} pred={w[1]} gold={w[2]}")
