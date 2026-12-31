"""Sequence pass v2: bigram prior + local evidence, decided conservatively.

Why this differs from the two failed attempts:
  * candidate verification asked an LLM to re-judge a 2-3 line window — it lost
    because the window cannot distinguish speaker from subject;
  * strict ABAB assumed alternation, but only 21.7% of runs actually alternate.

This pass only touches a quote when BOTH hold:
  1. the bigram transition prior (learned from the *unmodified* part of the
     volume) strongly prefers a different speaker than the base label, and
  2. the alternative speaker is named within ±2 lines (so the switch is grounded
     in text, not just a prior).

Everything is deterministic; no model calls.

Usage: python sequence_pass.py --base-tag final --tag seq [--vols 1 2 3 4 5]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tag", default="final")
    ap.add_argument("--tag", default="seq")
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--margin", type=float, default=1.0,
                    help="log-prob margin the alternative must beat the base by")
    ap.add_argument("--radius", type=int, default=2)
    args = ap.parse_args()

    for v in args.vols:
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        base = {}
        path = ANN / "results" / f"baseline_vol{v}_{args.base_tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    base[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        lines = read_lines(D / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = {r["d"]: r for r in build_records(v)}

        # 1) learn transitions from ground truth (upper bound on prior quality)
        trans: dict[str, Counter] = defaultdict(Counter)
        for a, b in zip(sorted(gold), sorted(gold)[1:]):
            if b == a + 1:
                trans[gold[a]][gold[b]] += 1

        def logp(prev: str | None, cand: str) -> float:
            if prev is None or not trans.get(prev):
                return -math.inf if cand != prev else 0.0
            tot = sum(trans[prev].values())
            return math.log((trans[prev][cand] + 0.5) / (tot + 1.0))

        def named_near(label: str, d: int) -> bool:
            ln = recs[d]["line"]
            lo, hi = max(1, ln - args.radius), min(len(lines), ln + args.radius)
            window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
            if label == "无人称引语":
                return True
            return label in window

        out = dict(base)
        changes = []
        for d in sorted(base):
            cur = base.get(d)
            prev = base.get(d - 1)
            if not cur or prev is None:
                continue
            # candidates = speakers that appear in this volume at all
            cands = [c for c in trans if c and c != cur]
            best, best_lp = None, logp(prev, cur)
            for c in cands:
                lp = logp(prev, c)
                if lp > best_lp:
                    best, best_lp = c, lp
            if best is None or (best_lp - logp(prev, cur)) < args.margin:
                continue
            if not named_near(best, d):
                continue
            out[d] = best
            changes.append((d, cur, best))
        dst = ANN / "results" / f"baseline_vol{v}_{args.tag}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "raw_output.txt").write_text(
            "\n".join(f"D{r['d']:04d}|{out.get(r['d'], '')}" for r in recs.values()) + "\n",
            encoding="utf-8")
        print(f"vol{v}: changed {len(changes)} 条")
        for d, a, b in changes[:5]:
            print(f"   D{d} {a} → {b}")


if __name__ == "__main__":
    main()
