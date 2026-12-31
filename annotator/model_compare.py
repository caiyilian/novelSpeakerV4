"""Compare several runs on the same slice: per-model accuracy and error overlap."""
from __future__ import annotations

import json
import pathlib
import sys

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
    pairs = [x.split("=") for x in sys.argv[4:]]  # name=tag
    reg = json.loads((D / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (D / f"work/vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    errs = {}
    for name, tag in pairs:
        pred = load(vol, tag)
        bad = set()
        for d in range(lo, hi + 1):
            if d not in gold or not pred.get(d):
                continue
            if (resolve_label(pred[d], reg) or pred[d]) != gold[d]:
                bad.add(d)
        errs[name] = bad
        print(f"{name:<8} {'/'.join([tag])[:28]:<30} 错 {len(bad):2d}  "
              f"准确 {100*(hi-lo+1-len(bad))/(hi-lo+1):.1f}%")

    names = list(errs)
    union = set().union(*errs.values())
    inter = set.intersection(*errs.values())
    print(f"\n错误并集 {len(union)}  交集 {len(inter)}")
    for n in names:
        only = errs[n] - set().union(*[errs[m] for m in names if m != n])
        print(f"  只有 {n} 错: {sorted(only)}")

    # majority vote over the runs
    votes: dict[int, str] = {}
    for d in range(lo, hi + 1):
        labels = []
        for name, tag in pairs:
            pred = load(vol, tag)
            if pred.get(d):
                labels.append(resolve_label(pred[d], reg) or pred[d])
        if not labels:
            continue
        top = max(set(labels), key=labels.count)
        if labels.count(top) >= 2:
            votes[d] = top
    ok = sum(1 for d, v in votes.items() if gold.get(d) == v)
    print(f"\n多数投票（>=2 票）：{ok}/{len(votes)} = "
          f"{100*ok/max(len(votes),1):.1f}%")


if __name__ == "__main__":
    main()
