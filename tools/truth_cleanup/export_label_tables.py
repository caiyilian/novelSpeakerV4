"""Export a small, committable label table from the cleaned registry.

The full registry (work/volN/registry.json) is large and lives outside git.
Production only needs the raw->canonical mapping, so this writes
`annotator/label_tables.json` (a few KB) which the normalizer falls back to.

Usage: python tools/truth_cleanup/export_label_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
OUT = ROOT / "annotator" / "label_tables.json"


def main() -> None:
    data = {}
    for v in range(1, 6):
        path = WORK / f"vol{v}" / "registry.json"
        if not path.exists():
            print(f"vol{v}: registry missing, skipped")
            continue
        reg = json.loads(path.read_text(encoding="utf-8"))
        mapping = {k: val for k, val in (reg.get("label_map") or {}).items() if k != val}
        canonicals = [c["canonical"] for c in reg.get("characters", [])]
        data[str(v)] = {"map": mapping, "canonicals": canonicals}
        print(f"vol{v}: {len(mapping)} mappings, {len(canonicals)} canonicals")
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
