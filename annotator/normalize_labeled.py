# -*- coding: utf-8 -*-
"""Normalize an existing labeled.txt (production post-processing, no model calls).

`labeled.txt` is **one speaker per line**, aligned 1:1 with the quotes in
`novel.txt`.  Pipeline use: after `run_label.py` writes it, run this to collapse
surface-form variants (`贤狼赫萝` / `伊弗` / `叶克伯` …) into canonical names.

    python normalize_labeled.py --volume 1 --dry-run
    python normalize_labeled.py --all                 # rewrite in place, keep .bak

Table: `annotator/label_tables.json` + `label_tables_global.json` (committed),
or `work/volN/registry.json` when present.  Missing table = file untouched.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import normalize_labels as nl  # noqa: E402

ROOT = HERE.parent
VOL_DATA = {1: ROOT / "data", **{n: ROOT / "data" / f"volume{n}" for n in range(2, 6)}}


def normalize_label_file(path: pathlib.Path, table: dict, dry_run: bool) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    out, changes = [], 0
    counter: dict[tuple[str, str], int] = {}
    for line in lines:
        raw = line.strip()
        if not raw:
            out.append(line)
            continue
        canon, rule = nl.resolve(raw, table)
        if canon and canon != raw:
            changes += 1
            counter[(raw, canon)] = counter.get((raw, canon), 0) + 1
            out.append(canon)
        else:
            out.append(raw)
    backup = None
    if changes and not dry_run:
        backup = path.with_name(path.name + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
    top = sorted(counter.items(), key=lambda kv: -kv[1])[:5]
    return {"path": str(path), "lines": len(lines), "changes": changes,
            "backup": str(backup) if backup else None,
            "top": [{"from": a, "to": b, "n": n} for (a, b), n in top]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--path", type=pathlib.Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets = []
    if args.path:
        targets = [(args.volume or 1, args.path)]
    else:
        vols = [args.volume] if args.volume else (range(1, 6) if args.all else [])
        for v in vols:
            p = VOL_DATA[v] / "labeled.txt"
            if p.exists():
                targets.append((v, p))
    if not targets:
        print("没有找到 labeled.txt（先跑 run_label.py）")
        return

    results = []
    for vol, path in targets:
        table = nl.load_table(vol)
        if table.get("_missing"):
            print(f"vol{vol}: 无实体表，跳过 {path.name}")
            continue
        res = normalize_label_file(path, table, args.dry_run)
        res["volume"] = vol
        results.append(res)
        suffix = "（dry-run，未写入）" if args.dry_run else ""
        print(f"vol{vol} {path.name}: {res['lines']} 行，改写 {res['changes']} 处{suffix}")
        for t in res["top"]:
            print(f"    {t['from']} → {t['to']}  ×{t['n']}")
        if res["backup"]:
            print(f"    备份 {pathlib.Path(res['backup']).name}")
    if results:
        out = ROOT / "work" / "normalize_labeled_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
