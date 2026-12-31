"""Merge swarm verdicts with the settled set and score the whole volume."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D, build_records  # noqa: E402

WORK = D / "work"


def main() -> None:
    vol = int(sys.argv[1])
    tag = sys.argv[2] if len(sys.argv) > 2 else "swarm1"
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    settled = json.loads((WORK / "swarm" / f"vol{vol}_settled.json").read_text(encoding="utf-8"))
    rows = json.loads((WORK / "swarm" / f"vol{vol}_{tag}.json").read_text(encoding="utf-8"))

    def ok(label: str, g: str) -> bool:
        return (resolve_label(label, reg) or label) == (resolve_label(g, reg) or g)

    base_c = sum(1 for d, lab in settled.items() if ok(lab, gold[int(d)]))
    swarm_c = base_c
    fixed = broke = 0
    for r in rows:
        d = r["d"]
        g = gold[d]
        b_ok = ok(r["base"], g)
        w_ok = ok(r["winner"], g)
        base_c += b_ok
        swarm_c += w_ok
        if w_ok and not b_ok:
            fixed += 1
        if b_ok and not w_ok:
            broke += 1
    total = len(settled) + len(rows)
    print(f"vol{vol}: 一致集 {len(settled)} + 分歧集 {len(rows)} = {total}")
    print(f"  分歧集：修正 +{fixed} 破坏 −{broke} 净 {fixed-broke:+d}")
    print(f"  基线 {base_c}/{total} = {100*base_c/total:.2f}%")
    print(f"  蜂群 {swarm_c}/{total} = {100*swarm_c/total:.2f}%")

    # write a merged prediction file for downstream rescoring
    recs = build_records(vol)
    merged = dict(settled)
    for r in rows:
        merged[str(r["d"])] = r["winner"]
    out = ANN / "results" / f"baseline_vol{vol}_{tag}_merged" / "raw_output.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"D{r['d']:04d}|{merged.get(str(r['d']), '')}"
                             for r in recs) + "\n", encoding="utf-8")
    print(f"  合并输出 → {out}")


if __name__ == "__main__":
    main()
