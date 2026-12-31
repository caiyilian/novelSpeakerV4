"""Summarise a prompt A/B: map each run's raw score to the v2-verified score."""
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402

WORK = ANN.parent / "work"


def load(tag: str, vol: int) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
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
    tags = sys.argv[4:]
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    groups = {"guard": [], "no-guard": []}
    for tag in tags:
        pred = load(tag, vol)
        ok = [d for d in range(lo, hi + 1)
              if gold.get(d) and pred.get(d) and (resolve_label(pred[d], reg) or pred[d]) == gold[d]]
        raw = [d for d in range(lo, hi + 1)
               if pred.get(d) and (resolve_label(pred[d], reg) or pred[d]) == gold.get(d)]
        key = "guard" if ("_ng" not in tag and (tag.startswith("g_") or "g3" in tag
                                               or tag.startswith("ab_on"))) else "no-guard"
        groups[key].append((tag, len(ok), len(raw), hi - lo + 1))

    print(f"vol{vol} D{lo}-D{hi} (n={hi-lo+1}) — 判定以 v2 为准")
    for key, rows in groups.items():
        if not rows:
            continue
        accs = [r[1] for r in rows]
        print(f"\n[{key}] runs={len(rows)}")
        for tag, ok, raw, n in rows:
            print(f"   {tag:<12} {ok}/{n} = {100*ok/n:.1f}%   (script 内建分 {raw}/{n})")
        print(f"   平均 {sum(accs)/len(accs):.1f}/{hi-lo+1} = "
              f"{100*sum(accs)/len(accs)/(hi-lo+1):.1f}%"
              f"   区间 {min(accs)}-{max(accs)} 条")


if __name__ == "__main__":
    main()
