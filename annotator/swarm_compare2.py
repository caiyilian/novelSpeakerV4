"""Compare two swarm runs on their agreement subset (vol-level)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"


def main() -> None:
    vol = int(sys.argv[1])
    a_tag, b_tag = sys.argv[2], sys.argv[3]
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    def load(tag):
        return {r["d"]: r for r in json.loads(
            (WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))}

    def canon(x):
        return resolve_label(x, reg) or x

    A, B = load(a_tag), load(b_tag)
    both = sorted(set(A) & set(B))
    agree = [d for d in both if canon(A[d]["winner"]) == canon(B[d]["winner"])]
    print(f"vol{vol}: 共同 {len(both)} 条，两版一致 {len(agree)} 条")
    for name, run in ((a_tag, A), (b_tag, B)):
        c = sum(1 for d in agree if canon(run[d]["winner"]) == canon(gold[d]))
        print(f"  一致子集上 {name}: 对 {c}/{len(agree)}")
    for name, run in ((a_tag, A), (b_tag, B)):
        c = sum(1 for d in both if canon(run[d]["winner"]) == canon(gold[d]))
        print(f"  全分歧集上 {name}: 对 {c}/{len(both)}")
    # oracle of the two
    c = sum(1 for d in both if canon(A[d]["winner"]) == canon(gold[d])
            or canon(B[d]["winner"]) == canon(gold[d]))
    print(f"  两版取并（任一正确）上限: {c}/{len(both)}")


if __name__ == "__main__":
    main()
