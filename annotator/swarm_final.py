"""Final assembly: choose a label per disputed row using the measured rules.

Evidence available (all pre-computed, no model calls here):
  W 窗口版蜂群（±25 行 × 6 票）        swarm2
  C 候选集版（整章 + 全章候选名单）      cand1
  P 分层版（整卷人物表 → 每行小候选）    pan1

Rules are fitted on vol4's signal matrix and applied verbatim to the others, so
the comparison stays honest:

  R1  三路一致且与基线不同        -> 采用（实测 64%）
  R2  三路一致且与基线相同        -> 基线（实测 90–93%）
  R3  P 与 W 一致但 C 不同        -> 采用（实测 100% / 80%）
  R4  其余                        -> 基线

Usage: python swarm_final.py --volume 4 --tag fin1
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
    ap.add_argument("--tag", default="fin1")
    ap.add_argument("--window", default="swarm2")
    ap.add_argument("--cand", default="cand1")
    ap.add_argument("--pantry", default="pan1")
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

    W, C, P = load(args.window), load(args.cand), load(args.pantry)
    final = {int(d): lab for d, lab in settled.items()}
    src = Counter()
    for d in sorted(set(W) | set(C) | set(P)):
        base = (P.get(d) or W.get(d) or C.get(d))["base"]
        w = canon(W[d]["winner"]) if d in W else ""
        c = canon(C[d]["winner"]) if d in C else ""
        p = canon(P[d]["winner"]) if d in P else ""
        if not (w and c and p):
            final[d] = base
            src["missing_signal"] += 1
            continue
        if w == c == p:
            if p != canon(base):
                final[d] = p
                src["R1_three_agree_change"] += 1
            else:
                final[d] = base
                src["R2_three_agree_same"] += 1
        elif p == w and c != w and p != canon(base):
            final[d] = p
            src["R3_P_eq_W"] += 1
        else:
            final[d] = base
            src["R4_keep_base"] += 1

    total = len(final)
    base_c = sum(1 for d, lab in settled.items() if ok(lab, gold[int(d)]))
    for d in sorted(set(W) | set(C) | set(P)):
        base_c += ok((P.get(d) or W.get(d) or C.get(d))["base"], gold[d])
    hit = sum(1 for d, lab in final.items() if ok(lab, gold[d]))
    print(f"vol{vol} {args.tag}: {dict(src)}")
    print(f"  基线 {base_c}/{total} = {100*base_c/total:.2f}%")
    print(f"  融合 {hit}/{total} = {100*hit/total:.2f}%")

    recs = build_records(vol)
    out = ANN / "results" / f"baseline_vol{vol}_{args.tag}" / "raw_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"D{r['d']:04d}|{final.get(r['d'], '')}" for r in recs) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()
