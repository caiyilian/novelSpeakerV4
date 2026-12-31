"""Swarm v6: 数据驱动的采纳规则（只改"多数证据支持"的行）。

From the signal matrix (vol4, 2026-12-31):
  * C == W            -> C correct 85–95%  (adopt if different from base)
  * C == base, W != base -> C correct 50–60% (risky: keep base)
  * C != W and C != base -> C correct 11–45% (nearly always wrong: keep base)

So the safe rule is: adopt C only when C agrees with W.  Everything else keeps
the baseline.  This module applies that rule and reports the volume score.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D, build_records  # noqa: E402

WORK = D / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="rule1")
    ap.add_argument("--window", default="swarm2")
    ap.add_argument("--chapter", default="cand1")
    ap.add_argument("--book", default="wb_full")
    ap.add_argument("--need-book", action="store_true",
                    help="额外要求整卷版与候选版一致")
    ap.add_argument("--min-window-votes", type=int, default=0)
    args = ap.parse_args()

    vol = args.volume
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    settled = json.loads((WORK / "swarm" / f"vol{vol}_settled.json").read_text(encoding="utf-8"))

    def load(tag):
        p = WORK / "swarm" / f"vol{vol}_{tag}.json"
        return {r["d"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    def ok(a: str, b: str) -> bool:
        return canon(a) == canon(b)

    W, C, B = load(args.window), load(args.chapter), load(args.book)
    final = {int(d): lab for d, lab in settled.items()}
    src = Counter()
    for d in sorted(set(W) | set(C) | set(B)):
        base = (W.get(d) or C.get(d) or B.get(d))["base"]
        wv = max(W[d]["votes"].values()) if d in W and W[d]["votes"] else 0
        w = canon(W[d]["winner"]) if d in W else ""
        c = canon(C[d]["winner"]) if d in C else ""
        b = canon(B[d]["winner"]) if d in B else ""
        adopt = None
        if w and c and w == c and wv >= args.min_window_votes and w != canon(base):
            adopt = w
            src["C_eq_W"] += 1
        elif not args.need_book and w and c and w == c and w != canon(base):
            adopt = w
            src["C_eq_W_weakW"] += 1
        if adopt and args.need_book:
            if not (b and b == c):
                adopt = None
        if adopt:
            final[d] = adopt
        else:
            final[d] = base
            src["keep_base"] += 1

    total = len(final)
    base_c = sum(1 for d, lab in settled.items() if ok(lab, gold[int(d)]))
    for d in sorted(set(W) | set(C) | set(B)):
        base_c += ok((W.get(d) or C.get(d) or B.get(d))["base"], gold[d])
    hit = sum(1 for d, lab in final.items() if ok(lab, gold[d]))
    print(f"vol{vol} {args.tag}: {dict(src)}")
    print(f"  基线 {base_c}/{total} = {100*base_c/total:.2f}%")
    print(f"  规则 {hit}/{total} = {100*hit/total:.2f}%")

    recs = build_records(vol)
    out = ANN / "results" / f"baseline_vol{vol}_{args.tag}" / "raw_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"D{r['d']:04d}|{final.get(r['d'], '')}" for r in recs) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()
