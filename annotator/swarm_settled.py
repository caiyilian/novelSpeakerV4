"""Save the unanimous-agree set (8 runs) as a reusable "既定结论" block.

Rows where every independent run produced the same label are treated as settled:
the swarm does not need to re-derive them, so the debate can focus compute on
the disputed rows.  Also records the vote tally for later use as a prior.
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
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"
RUNS = ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"]


def main() -> None:
    out_dir = WORK / "swarm"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for v in range(1, 6):
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        runs = {}
        for t in RUNS:
            path = ANN / "results" / f"baseline_vol{v}_{t}" / "raw_output.txt"
            if not path.exists():
                continue
            d = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                if "|" in line:
                    a, b = line.split("|", 1)
                    try:
                        d[int(a.lstrip("D"))] = b.strip()
                    except ValueError:
                        pass
            runs[t] = d

        settled, disputed = {}, {}
        for d, g in gold.items():
            labels = [resolve_label(r[d], reg) or r[d] for r in runs.values() if r.get(d)]
            if not labels:
                continue
            cnt = Counter(labels)
            top, freq = cnt.most_common(1)[0]
            if freq == len(labels):
                settled[str(d)] = top
            else:
                disputed[str(d)] = {"votes": dict(cnt), "label": top, "n": len(labels)}

        (out_dir / f"vol{v}_settled.json").write_text(
            json.dumps(settled, ensure_ascii=False), encoding="utf-8")
        (out_dir / f"vol{v}_disputed.json").write_text(
            json.dumps(disputed, ensure_ascii=False, indent=1), encoding="utf-8")
        acc_settled = sum(1 for d, lab in settled.items()
                          if (resolve_label(lab, reg) or lab) ==
                          (resolve_label(gold[int(d)], reg) or gold[int(d)]))
        acc_disp = sum(1 for d, info in disputed.items()
                       if (resolve_label(info["label"], reg) or info["label"]) ==
                       (resolve_label(gold[int(d)], reg) or gold[int(d)]))
        summary[v] = {"settled": len(settled), "settled_correct": acc_settled,
                      "disputed": len(disputed), "disputed_correct": acc_disp,
                      "total": len(settled) + len(disputed)}
        print(f"vol{v}: 一致 {len(settled)}（其中对 {acc_settled}，"
              f"{100*acc_settled/max(len(settled),1):.2f}%） | "
              f"有分歧 {len(disputed)}（投票对 {acc_disp}）")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    tot_s = sum(x["settled"] for x in summary.values())
    tot_sc = sum(x["settled_correct"] for x in summary.values())
    tot_d = sum(x["disputed"] for x in summary.values())
    print(f"\n全卷：一致 {tot_s}（对 {tot_sc}，{100*tot_sc/tot_s:.2f}%）"
          f" + 有分歧 {tot_d}")


if __name__ == "__main__":
    main()
