# -*- coding: utf-8 -*-
"""Deterministic label normalizer (production post-processing).

Turns whatever surface form a model emits into the entity table's canonical
label, using ONLY mechanical rules:
  1. non-person spellings  -> 无人称引语
  2. exact registry alias  -> canonical
  3. group-prefix variants -> canonical  (e.g. 米隆商行的成员 -> 米隆商行的人)
  4. never rewrite a label that names a *different* entity

The table is built from the cleaned ground truth (``work/volN/registry.json``,
built by ``tools/truth_cleanup``).  If that file is absent the normalizer stays
inert and says so — it never guesses.

CLI
  python normalize_labels.py --volume 4 --input results/x/raw_output.txt
  python normalize_labels.py --all --results-dir results
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[0]
WORK = ROOT / "work"
RES = HERE / "results"
VOL = {1: ROOT / "data", **{n: ROOT / "data" / f"volume{n}" for n in range(2, 6)}}

NP_EQUIV = {"无人称引语", "非人物发声", "非人物", "非人物发声", "无", ""}


def canon_np(label: str) -> str:
    label = (label or "").strip()
    return "无人称引语" if label in NP_EQUIV else label


def _merge_global(table: dict, entities: dict) -> dict:
    """Add aliases that are globally unique but absent from this volume's table.

    `伊弗` only appears as a surface form inside volume 5; when another volume's
    run emits it the local registry cannot resolve it.  Only aliases that map to
    exactly one canonical across all five volumes are in the global table, so
    merging can never fuse two different entities.
    """
    gpath = ROOT / "annotator" / "label_tables_global.json"
    if not gpath.exists():
        return {"_missing": not bool(table or entities), "map": table, "entities": entities}
    g = json.loads(gpath.read_text(encoding="utf-8"))
    merged = dict(table)
    for raw, can in (g.get("map") or {}).items():
        merged.setdefault(raw, can)
    for c in g.get("canonicals") or []:
        entities.setdefault(c, {})
    return {"_missing": not bool(merged or entities), "map": merged, "entities": entities,
            "_global": True}


def load_table(volume: int) -> dict:
    """Build the rewrite table from the cleaned ground truth.

    Sources, in order:
      1. ``work/volN/registry.json``  — full per-volume registry (dev machines)
      2. ``annotator/label_tables.json`` + ``label_tables_global.json`` — committed
    Without any of them the normalizer stays inert (``_missing``), never guesses.
    Both paths get the cross-volume fallback merged in.
    """
    path = WORK / f"vol{volume}" / "registry.json"
    if path.exists():
        reg = json.loads(path.read_text(encoding="utf-8"))
        entities = {c["canonical"]: c for c in reg.get("characters", [])}
        table = {raw: can for raw, can in (reg.get("label_map") or {}).items() if raw != can}
        for c in reg.get("characters", []):
            for a in c.get("unique_aliases") or []:
                table.setdefault(a, c["canonical"])
        return _merge_global(table, entities)

    small = ROOT / "annotator" / "label_tables.json"
    if small.exists():
        data = json.loads(small.read_text(encoding="utf-8"))
        entry = data.get(str(volume)) or {}
        table = dict(entry.get("map") or {})
        entities = {c: {} for c in (entry.get("canonicals") or [])}
        return _merge_global(table, entities)

    return _merge_global({}, {})


ROLE_SUFFIX = ("手下", "员工", "职员", "同伴", "成员", "的人", "商行", "店里", "的店")
SAFE_SUFFIX = ("先生", "小姐", "大人", "阁下", "夫人", "女士", "老板")


def _norm_key(s: str) -> str:
    return re.sub(r"[的\s·•‧・]", "", s or "")


def resolve(label: str, table: dict) -> tuple[str, str]:
    """Return (canonical, rule). rule is 'exact' | 'prefix' | 'none'."""
    label = canon_np(label)
    if not label:
        return label, "none"
    mapping = table.get("map") or {}
    if label in mapping:
        return mapping[label], "exact"
    entities = table.get("entities") or {}
    if label in entities:
        return label, "none"
    key = _norm_key(label)
    for can in entities:
        if _norm_key(can) == key:
            return can, "exact"
    # prefix rule is only safe for honorifics: "罗伦斯先生" -> "罗伦斯".
    # Role words like 手下/员工/成员 change WHO the speaker is, so never map them.
    for suf in SAFE_SUFFIX:
        if key.endswith(_norm_key(suf)) and len(key) > len(_norm_key(suf)):
            head = key[: -len(_norm_key(suf))]
            for can in entities:
                if _norm_key(can) == head:
                    return can, "prefix"
            break
    return label, "none"


def normalize_output(text: str, table: dict) -> tuple[str, dict]:
    out_lines, stats = [], {"exact": 0, "prefix": 0, "none": 0, "rows": 0}
    for line in text.splitlines():
        line = line.rstrip("\n")
        if not line.strip():
            continue
        m = re.match(r"^(D?\d+)\s*[|｜:：\t]\s*(.+)$", line.strip())
        if not m:
            out_lines.append(line)
            continue
        did, label = m.group(1), m.group(2).strip()
        can, rule = resolve(label, table)
        stats[rule] = stats.get(rule, 0) + 1
        stats["rows"] += 1
        out_lines.append(f"{did}|{can}")
    return "\n".join(out_lines) + "\n", stats


def process_folder(folder: pathlib.Path, table: dict, write: bool = True) -> dict | None:
    src = folder / "raw_output.txt"
    if not src.exists():
        return None
    text = src.read_text(encoding="utf-8")
    new, stats = normalize_output(text, table)
    stats["changed"] = sum(1 for a, b in zip(
        [l.split("|")[-1] for l in text.splitlines() if "|" in l],
        [l.split("|")[-1] for l in new.splitlines() if "|" in l]) if a != b)
    if write:
        dst = folder / "raw_output.normalized.txt"
        dst.write_text(new, encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--input", type=pathlib.Path)
    ap.add_argument("--results-dir", type=pathlib.Path, default=RES)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    volumes = range(1, 6) if args.all else [args.volume]
    report = {}
    for v in volumes:
        if v is None:
            continue
        table = load_table(v)
        if table["_missing"]:
            print(f"vol{v}: no registry (run tools/truth_cleanup first) — skipped")
            continue
        if args.input:
            text = args.input.read_text(encoding="utf-8")
            new, stats = normalize_output(text, table)
            if not args.dry_run:
                args.input.with_suffix(".normalized.txt").write_text(new, encoding="utf-8")
            print(f"vol{v} {args.input.name}: {stats}")
            continue
        folders = sorted(p for p in args.results_dir.glob(f"baseline_vol{v}*") if p.is_dir())
        for folder in folders:
            stats = process_folder(folder, table, write=not args.dry_run)
            if stats:
                report[f"{folder.name}"] = stats
                print(f"{folder.name}: rows={stats['rows']} changed={stats['changed']} "
                      f"(exact={stats['exact']}, prefix={stats['prefix']})", flush=True)
    if report:
        out = WORK / "normalize_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
