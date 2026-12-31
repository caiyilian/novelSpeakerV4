"""Selective fallback: use the whole-book verdict ONLY where the windowed swarm
lacks strong consensus.  Both runs already exist, so this is free to evaluate.

Rule:
  * windowed swarm has >=5/6 agreement  -> keep it (it is 82% correct there)
  * otherwise                          -> use the whole-book verdict if the two
                                          whole-book agents agree with each other,
                                          else keep the baseline
"""
from __future__ import annotations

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
    vol = int(sys.argv[1])
    win_tag = sys.argv[2] if len(sys.argv) > 2 else "swarm2"
    book_tag = sys.argv[3] if len(sys.argv) > 3 else "wb_full"
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    settled = json.loads((WORK / "swarm" / f"vol{vol}_settled.json").read_text(encoding="utf-8"))
    win = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_{win_tag}.json").read_text(encoding="utf-8"))}
    book = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_{book_tag}.json").read_text(encoding="utf-8"))}

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    def ok(a: str, b: str) -> bool:
        return canon(a) == canon(b)

    final = {int(d): lab for d, lab in settled.items()}
    src = Counter()
    for d, w in win.items():
        top = max(w["votes"].values()) if w["votes"] else 0
        b = book.get(d)
        if top >= 5:
            final[d] = w["winner"]
            src["window_strong"] += 1
        elif b and b["n"] >= 2 and len(set(map(canon, b["raw"]))) == 1:
            final[d] = b["winner"]
            src["book_consensus"] += 1
        elif top >= 4:
            final[d] = w["winner"]
            src["window_4of6"] += 1
        else:
            final[d] = w["base"]
            src["keep_base"] += 1

    total = len(final)
    base_total = 0
    for d, lab in settled.items():
        base_total += ok(lab, gold[int(d)])
    for d, w in win.items():
        base_total += ok(w["base"], gold[d])
    hit = sum(1 for d, lab in final.items() if ok(lab, gold[d]))
    print(f"vol{vol}: 规则来源 {dict(src)}")
    print(f"  基线 {base_total}/{total} = {100*base_total/total:.2f}%")
    print(f"  混合 {hit}/{total} = {100*hit/total:.2f}%")

    recs = build_records(vol)
    out = ANN / "results" / f"baseline_vol{vol}_hybrid" / "raw_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"D{r['d']:04d}|{final.get(r['d'], '')}" for r in recs) + "\n",
                   encoding="utf-8")
    print(f"  合并输出 → {out}")


if __name__ == "__main__":
    main()
