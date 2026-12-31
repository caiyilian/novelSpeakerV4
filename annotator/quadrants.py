"""Break attribution errors into four quadrants: person/NP × person/NP."""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    quad = Counter()
    total = 0
    examples = {}
    for v in range(1, 6):
        reg = json.loads((ROOT / f"work/vol{v}/registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        pred = {}
        path = ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    pred[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        for d, g in gold.items():
            p = pred.get(d)
            if p is None:
                continue
            total += 1
            gc = resolve_label(g, reg) or g
            pc = resolve_label(p, reg) or p
            if gc == pc:
                continue
            key = (("NP" if gc == "无人称引语" else "PERSON"),
                   ("NP" if pc == "无人称引语" else "PERSON"))
            quad[key] += 1
            examples.setdefault(key, []).append((v, d, pc, gc))

    print(f"run={tag} 总条数={total}")
    names = {("PERSON", "PERSON"): "人→人（认错人）",
             ("PERSON", "NP"): "人→无人称（漏判发言）",
             ("NP", "PERSON"): "无人称→人（过判发言）",
             ("NP", "NP"): "NP→NP"}
    for key, n in quad.most_common():
        print(f"  {names[key]:<18} {n:4d}  ({100*n/total:.2f}% of all)")
    print("\n样例：")
    for key, rows in examples.items():
        print(f"[{names[key]}]")
        for v, d, pc, gc in rows[:5]:
            print(f"   vol{v} D{d} pred={pc} gold={gc}")


if __name__ == "__main__":
    main()
