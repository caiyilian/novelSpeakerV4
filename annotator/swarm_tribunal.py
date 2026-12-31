"""Swarm v5: 三方判决 + 共识分级采纳。

三路相互独立的证据：
  A. 窗口版蜂群（±25 行 × 6 票，强共识才信）      swarm2
  B. 章节级候选集判定（每章一次请求 × 2 模型）      cand1
  C. 整卷通读（每卷一次请求 × 2 模型）              wb_full

采纳规则按"证据强度"排序，**只有两路以上独立同意时才改基线**：
  1. A 强共识（≥5/6）                       -> A
  2. A 与 B 一致（均非基线）                 -> A
  3. B 与 C 一致（均非基线）                 -> B
  4. 仅 B 或仅 C 与基线不同                 -> 保留基线（单路证据不足）
  5. 其余                                  -> 保留基线

用法：python swarm_tribunal.py --volume 4 --tag tri1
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
    ap.add_argument("--tag", default="tri1")
    ap.add_argument("--window", default="swarm2")
    ap.add_argument("--chapter", default="cand1")
    ap.add_argument("--book", default="wb_full")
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

    W, C, B = load(args.window), load(args.chapter), load(args.book)

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    def ok(a: str, b: str) -> bool:
        return canon(a) == canon(b)

    final = {int(d): lab for d, lab in settled.items()}
    src = Counter()
    for d in sorted(set(W) | set(C) | set(B)):
        base = (W.get(d) or C.get(d) or B.get(d))["base"]
        w = canon(W[d]["winner"]) if d in W else None
        w_votes = max(W[d]["votes"].values()) if d in W and W[d]["votes"] else 0
        c = canon(C[d]["winner"]) if d in C else None
        c_n = C[d]["n"] if d in C else 0
        b = canon(B[d]["winner"]) if d in B else None
        b_n = B[d]["n"] if d in B else 0

        if d in W and w_votes >= 5 and w != canon(base):
            final[d] = w
            src["A_strong"] += 1
        elif w and c and w == c and w != canon(base):
            final[d] = w
            src["A_and_B"] += 1
        elif b and c and c_n >= 2 and b_n >= 2 and b == c and b != canon(base):
            final[d] = b
            src["B_and_C"] += 1
        else:
            final[d] = base
            src["keep_base"] += 1

    total = len(final)
    base_hit = sum(1 for d, lab in final.items() if ok(lab, gold[d]) and src["keep_base"]
                   and False)  # placeholder
    # 真正的基线分：settled + 每个分歧行的 base
    base_c = sum(1 for d, lab in settled.items() if ok(lab, gold[int(d)]))
    for d in sorted(set(W) | set(C) | set(B)):
        base_c += ok(final[d] if False else (W.get(d) or C.get(d) or B.get(d))["base"], gold[d])
    hit = sum(1 for d, lab in final.items() if ok(lab, gold[d]))
    print(f"vol{vol} {args.tag}: 来源 {dict(src)}")
    print(f"  基线 {base_c}/{total} = {100*base_c/total:.2f}%")
    print(f"  三方 {hit}/{total} = {100*hit/total:.2f}%")

    recs = build_records(vol)
    out = ANN / "results" / f"baseline_vol{vol}_{args.tag}" / "raw_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"D{r['d']:04d}|{final.get(r['d'], '')}" for r in recs) + "\n",
                   encoding="utf-8")
    print(f"  → {out}")


if __name__ == "__main__":
    main()
