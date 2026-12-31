"""Why did the verifier fail? Print the exact text it saw for each bad flip."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines, ROOT  # noqa: E402

vol = int(sys.argv[1])
tag = sys.argv[2]
ids = [int(x) for x in sys.argv[3:]]
lines = read_lines(ROOT / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
recs = {r["d"]: r for r in build_records(vol)}
log = {r["d"]: r for r in json.loads(
    (ANN / "results" / f"baseline_vol{vol}_{tag}" / "candidate_log.json").read_text(encoding="utf-8"))}

for d in ids:
    r = recs[d]
    row = log.get(d, {})
    print("=" * 70)
    print(f"D{d} L{r['line']} {r['quote'][:40]}")
    print(f"  base={row.get('base')} picked={row.get('chosen')} cands={row.get('cands')}")
    for k in range(max(1, r["line"] - 5), min(len(lines), r["line"] + 5) + 1):
        print(("  >>" if k == r["line"] else "    ") + f"L{k} {lines[k-1][:92]}")
