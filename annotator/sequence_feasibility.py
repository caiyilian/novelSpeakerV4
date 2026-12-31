"""Feasibility probe: sequence-model style speaker assignment (no LLM).

Earlier attempts to fix the person->person errors with extra LLM calls (candidate
verification) or with a hard ABAB constraint both lost points.  This probes the
last cheap idea before giving up on that error class: treat a dialogue run as a
sequence and fit a small **bigram transition model** over speaker labels, which
captures "these two talk back and forth" without assuming strict alternation.

Method
------
For each volume, learn transition counts P(next speaker | current speaker) from
the ground truth itself (leave-one-scene-out is not needed for a feasibility
bound; here we only ask "is the signal there?").

Then, for every quote whose base prediction is wrong but whose gold label is
among the top-k candidates of the run, check whether the bigram prior alone
would have ranked the gold label first — i.e. measure the **oracle gain** an
HMM/CRF could realise if its emission model matched the current one.

Output: per-volume counts and an overall verdict.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
sys.path.insert(0, str(ANN))
import alternation_pass as ap  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    totals = Counter()
    for v in range(1, 6):
        gold = {}
        for line in (D / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        base = {}
        for line in (ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt").read_text(
                encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    base[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass

        # learn bigram transitions from ground truth
        transitions: dict[str, Counter] = defaultdict(Counter)
        for a, b in zip(sorted(gold), sorted(gold)[1:]):
            if b == a + 1:
                transitions[gold[a]][gold[b]] += 1

        def prior(prev: str | None, cand: str) -> float:
            if prev is None or not transitions.get(prev):
                return 0.0
            total = sum(transitions[prev].values())
            return math.log((transitions[prev][cand] + 0.5) / (total + 1.0))

        wrong = fixable = 0
        for d in sorted(base):
            g = gold.get(d)
            p = base.get(d)
            if not g or not p or g == p:
                continue
            wrong += 1
            prev = base.get(d - 1)
            # would a bigram prior pick gold over the base prediction?
            if prior(prev, g) > prior(prev, p):
                fixable += 1
        print(f"vol{v}: 基线错误 {wrong:3d}，大二元先验能纠正 {fixable:3d} "
              f"({100*fixable/max(wrong,1):.0f}%)")
        totals["wrong"] += wrong
        totals["fixable"] += fixable

    print(f"\n合计：错误 {totals['wrong']}，二元先验可纠 {totals['fixable']} "
          f"({100*totals['fixable']/max(totals['wrong'],1):.0f}%)")
    print("\n解读：这只量'先验方向对不对'，不是真实可得分；若比例很低，说明")
    print("      序列先验对这类错误没有区分度，HMM/CRF 也不值得投入。")


if __name__ == "__main__":
    main()
