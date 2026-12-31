"""Print every changed-layer disagreement with context, for hand adjudication."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines  # noqa: E402

vol = int(sys.argv[1])
audit = json.loads((ROOT / f"work/vol{vol}/changed_audit.json").read_text(encoding="utf-8"))
lines = read_lines(ROOT / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
recs = {r["d"]: r for r in build_records(vol)}

for a in audit:
    if a["agree"] is not False:
        continue
    d = a["d"]
    ln = recs[d]["line"]
    print("=" * 72)
    print(f"vol{vol} D{d} L{ln}  v1={a['v1']} → v2={a['v2']}   fresh={a['fresh']} "
          f"[{a['source']}]")
    print(f"  {a['quote'][:60]}")
    for k in range(max(1, ln - 3), min(len(lines), ln + 3) + 1):
        print(("  >>" if k == ln else "    ") + f"L{k} {lines[k-1][:96]}")
