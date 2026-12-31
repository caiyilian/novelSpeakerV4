"""Scan answers_v2 for changes the widened meta guard would now block."""
import json
import sys

sys.path.insert(0, ".")
import meta_guard  # noqa: E402
from dataset import ROOT, build_records, read_lines  # noqa: E402

for v in range(1, 6):
    path = ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt")
    lines = read_lines(path)
    fin = [json.loads(l) for l in open(
        ROOT / f"work/vol{v}/final_decisions.jsonl", encoding="utf-8")]
    hits = []
    for r in fin:
        if r.get("final") == r.get("v1_canon") or r["final"] == "无人称引语":
            continue
        if meta_guard.is_meta(r["quote"], r["line"], lines):
            hits.append(r)
    print(f"vol{v}: {len(hits)} suspect changes")
    for r in hits:
        src = r.get("source", "")
        print(f"   D{r['d']} {r['v1']}->{r['final']} [{src}] | {r['quote'][:28]}")
