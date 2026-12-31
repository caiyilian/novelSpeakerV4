"""Whole-book swarm with conservative adoption: only take a label when the
whole-book agents agree with each other AND disagree with the baseline in a
consistent way; otherwise keep the small-window swarm verdict."""

"""Merge multiple swarm runs with a priority rule and score the whole volume."""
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
    tags = sys.argv[2:] or ["swarm2"]
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    settled = json.loads((WORK / "swarm" / f"vol{vol}_settled.json").read_text(encoding="utf-8"))

    def ok(label: str, g: str) -> bool:
        return (resolve_label(label, reg) or label) == (resolve_label(g, reg) or g)

    runs = []
    for t in tags:
        p = WORK / "swarm" / f"vol{vol}_{t}.json"
        if p.exists():
            runs.append((t, {r["d"]: r for r in json.loads(p.read_text(encoding="utf-8"))}))

    merged = {int(d): lab for d, lab in settled.items()}
    detail = []
    for d in sorted(merged):
        pass
    # disputed ids come from the first run
    disputed_ids = sorted(runs[0][1]) if runs else []
    for d in disputed_ids:
        picks = []
        for t, rows in runs:
            r = rows.get(d)
            if r:
                picks.append((t, r["winner"], r.get("votes") or {}, r.get("n") or 0))
        merged[d] = picks[0][1] if picks else ""
        detail.append((d, picks))

    base_c = swarm_c = 0
    for d, lab in merged.items():
        base_c += ok(runs[0][1][d]["base"] if d in runs[0][1] else lab, gold[d])
        swarm_c += ok(lab, gold[d])
    total = len(merged)
    print(f"vol{vol} tags={tags}: {swarm_c}/{total} = {100*swarm_c/total:.2f}%")
    for t, rows in runs:
        c = sum(1 for d, r in rows.items() if ok(r["winner"], gold[d]))
        n = len(rows)
        print(f"  {t}: 分歧集 {c}/{n}")


if __name__ == "__main__":
    main()
