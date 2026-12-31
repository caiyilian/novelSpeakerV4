"""Compare a partial run against another run on the same D-range (prompt A/B)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402


def load(tag: str, vol: int) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def acc(pred: dict[int, str], gold: dict[int, str], reg: dict, lo: int, hi: int):
    ok = n = 0
    wrong = []
    for i in range(lo, hi + 1):
        if i not in gold or not pred.get(i):
            continue
        n += 1
        p = resolve_label(pred[i], reg) or pred[i]
        if p == gold[i]:
            ok += 1
        else:
            wrong.append((i, pred[i], gold[i]))
    return ok, n, wrong


if __name__ == "__main__":
    vol = int(sys.argv[1])
    tags = sys.argv[2:4]
    lo, hi = int(sys.argv[4]), int(sys.argv[5])
    reg = json.loads((ANN.parent / "work" / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (ANN.parent / "work" / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    results = {}
    for tag in tags:
        ok, n, wrong = acc(load(tag, vol), gold, reg, lo, hi)
        results[tag] = (ok, n, wrong)
        print(f"{tag:<12} {ok}/{n} = {100*ok/max(n,1):.1f}%")
    if len(tags) == 2:
        a, b = tags
        print(f"delta: {results[a][0] - results[b][0]:+d} 条")
        print(f"--- {a} 的错误 ---")
        for w in results[a][2][:15]:
            print(f"  D{w[0]} pred={w[1]} gold={w[2]}")
