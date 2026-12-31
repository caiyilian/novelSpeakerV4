"""Cross-volume label normalizer.

Per-volume registries cannot map a *cross-volume* alias: `伊弗` is only a
surface form inside volume 5, so when another run emits it the vol-4 table has
no idea. This builds one shared table from all five registries — safe because
canonical names are globally unique in this series (罗伦斯 / 赫萝 / 芙洛儿 …).

Usage:
    python tools/truth_cleanup/export_label_tables.py      # per-volume (keep)
    python tools/truth_cleanup/export_global_table.py      # add global fallback
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
OUT = ROOT / "annotator" / "label_tables_global.json"


def main() -> None:
    mapping: dict[str, str] = {}
    owners: dict[str, set[str]] = defaultdict(set)
    canonicals: set[str] = set()

    for v in range(1, 6):
        path = WORK / f"vol{v}" / "registry.json"
        if not path.exists():
            print(f"vol{v}: registry missing, skipped")
            continue
        reg = json.loads(path.read_text(encoding="utf-8"))
        for c in reg.get("characters", []):
            canonicals.add(c["canonical"])
        for raw, can in (reg.get("label_map") or {}).items():
            if raw != can:
                owners[raw].add(can)
        for c in reg.get("characters", []):
            for a in c.get("unique_aliases") or []:
                owners[a].add(c["canonical"])

    conflicts = []
    for raw, cans in owners.items():
        if len(cans) == 1:
            can = next(iter(cans))
            if raw != can:
                mapping[raw] = can
        elif raw not in canonicals:
            conflicts.append((raw, sorted(cans)))

    data = {"map": mapping, "canonicals": sorted(canonicals)}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"global table: {len(mapping)} mappings, {len(canonicals)} canonicals "
          f"→ {OUT} ({OUT.stat().st_size} bytes)")
    if conflicts:
        print(f"ambiguous aliases kept OUT of the table ({len(conflicts)}):")
        for raw, cans in conflicts[:20]:
            print(f"   {raw} → {cans}")


if __name__ == "__main__":
    main()
