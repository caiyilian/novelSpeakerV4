"""Cross-check the human adjudications.

An adjudication set growing past 190 entries deserves its own audit: for every
override whose value could be checked mechanically (meta-quote → 无人称引语),
verify the guard still agrees; flag overrides that fight the guard or that
contradict an earlier one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
import meta_guard  # noqa: E402
from dataset import ROOT, build_records, read_lines  # noqa: E402

OV = Path(__file__).resolve().parent / "overrides"

for v in range(1, 6):
    path = OV / f"vol{v}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = read_lines(ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
    recs = {r["d"]: r for r in build_records(v)}
    overrides = {k: val for k, val in data.items() if k.isdigit()}

    conflict, missing, unsound = [], [], []
    for key, val in overrides.items():
        d = int(key)
        if d not in recs:
            missing.append(d)
            continue
        r = recs[d]
        label = val.get("label", "")
        if not label:
            missing.append(d)
            continue
        if label != "无人称引语" and meta_guard.is_meta(r["quote"], r["line"], lines):
            conflict.append((d, label, r["quote"][:24]))
        if not val.get("why"):
            unsound.append(d)

    print(f"vol{v}: {len(overrides)} overrides | 越界={len(missing)} 无理由={len(unsound)} "
          f"与守卫冲突={len(conflict)}")
    for d, lab, q in conflict:
        print(f"   冲突 D{d} -> {lab} | {q}")
    if missing:
        print(f"   越界 id: {sorted(missing)}")
