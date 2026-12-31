"""Diff two partial runs item by item (prompt A/B diagnosis)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402

WORK = ANN.parent / "work"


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


def main() -> None:
    vol = int(sys.argv[1])
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    tags = sys.argv[4:]
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    errors = {}
    for tag in tags:
        pred = load(tag, vol)
        bad = []
        for d in range(lo, hi + 1):
            if d not in gold or not pred.get(d):
                continue
            p = resolve_label(pred[d], reg) or pred[d]
            if p != gold[d]:
                bad.append((d, p, gold[d]))
        errors[tag] = bad
        print(f"{tag}: {len(bad)} wrong of {hi-lo+1}")
        for d, p, g in bad:
            print(f"   D{d} pred={p} gold={g}")
    if len(tags) == 2:
        a, b = tags
        sa = {x[0] for x in errors[a]}
        sb = {x[0] for x in errors[b]}
        print(f"\nsame errors: {sorted(sa & sb)}")
        print(f"{a} only  : {sorted(sa - sb)}")
        print(f"{b} only  : {sorted(sb - sa)}")


if __name__ == "__main__":
    main()
