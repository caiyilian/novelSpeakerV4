"""Build a per-volume registry from label groups + entity discovery."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from dataset import ROOT, read_lines

WORK = ROOT / "work"
SPECIAL = {"无人称引语", "非人物发声", "非人物"}
PLURAL_HINTS = ("多指", "泛称", "群体", "多人")


def norm(s: str) -> str:
    return re.sub(r"[·•‧・\s]", "", s or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    novel = "\n".join(read_lines(vdir / "novel.txt"))

    groups_path = WORK / f"vol{args.volume}" / "label_groups.json"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))["groups"]

    merged_path = WORK / f"vol{args.volume}" / "entities_merged.json"
    merged = {}
    if merged_path.exists():
        for c in json.loads(merged_path.read_text(encoding="utf-8"))["characters"]:
            merged.setdefault(norm(c["canonical"]), c)

    chars, label_map, unsafe = [], {}, []
    for i, g in enumerate(groups, 1):
        can = g.get("canonical", "").strip()
        labels = [x.strip() for x in g.get("labels", []) if x.strip()]
        note = g.get("note", "") or ""
        is_generic = any(h in note for h in PLURAL_HINTS)
        m = merged.get(norm(can), {})
        aliases = [x for x in labels if x and x != can]
        entry = {
            "id": f"E{i:02d}",
            "canonical": can,
            "unique_aliases": aliases,
            "generic_refs": m.get("generic_refs", []),
            "kind": g.get("kind", "person"),
            "generic": is_generic,
            "labels": labels,
            "first_line": m.get("first_line", 0),
            "evidence_line": m.get("evidence_line", 0),
            "count": novel.count(can),
            "note": note,
            "source_entities": [x for x in g.get("labels", [])],
        }
        chars.append(entry)

        # Safe normalization: only non-generic groups, and never map a label that
        # is also used by another group.
        owners = {}
        for other in groups:
            for lab in other.get("labels", []):
                owners.setdefault(lab, set()).add(other.get("canonical"))
        for lab in labels:
            if lab == can:
                continue
            if len(owners.get(lab, set())) > 1:
                unsafe.append(lab)
                continue
            # Intra-group variants always normalize to the group canonical, even
            # for a collective/generic group: "米隆商行成员" is the same group as
            # "米隆商行的人".  The danger we guard against is a label that names
            # *different* entities, which the owners check above already covers.
            label_map[lab] = can
            if is_generic:
                unsafe.append(lab)

    # Ensure every label in the answer inventory is accounted for.
    all_labels = set()
    for r in (WORK / f"vol{args.volume}" / "quotes.jsonl").read_text(encoding="utf-8").splitlines():
        for p in json.loads(r)["v1"].split("|"):
            if p.strip():
                all_labels.add(p.strip())

    patch_path = Path(__file__).resolve().parent / "overrides" / f"registry_vol{args.volume}.json"
    if patch_path.exists():
        patch = json.loads(patch_path.read_text(encoding="utf-8"))
        for e in patch.get("add_entities") or []:
            can = e["canonical"]
            chars.append({
                "id": f"X{len(chars)+1:02d}", "canonical": can,
                "unique_aliases": [x for x in e.get("labels", []) if x != can],
                "generic_refs": [], "kind": e.get("kind", "person"),
                "generic": bool(e.get("generic")), "labels": e.get("labels", [can]),
                "first_line": e.get("first_line", 0), "evidence_line": e.get("evidence_line", 0),
                "count": novel.count(can), "note": e.get("note", ""),
                "source_entities": e.get("labels", [can]),
            })
            label_map[can] = can
        label_map.update(patch.get("label_map") or {})
        for can, aliases in (patch.get("add_aliases") or {}).items():
            for c in chars:
                if c["canonical"] == can:
                    c["unique_aliases"] = sorted(set(c["unique_aliases"]) | set(aliases))
            for a in aliases:
                label_map.setdefault(a, can)
        for old, new in (patch.get("rename") or {}).items():
            for c in chars:
                if c["canonical"] == old:
                    c["unique_aliases"] = sorted(set(c["unique_aliases"]) | {old})
                    c["labels"] = sorted(set(c["labels"]) | {old})
                    c["canonical"] = new
            label_map = {k: (new if v == old else v) for k, v in label_map.items()}
            label_map[old] = new
        for c in chars:
            if c["canonical"] in (patch.get("generic") or []):
                c["generic"] = True
        print(f"  registry patch: +{len(patch.get('add_entities') or [])} entities, "
              f"+{len(patch.get('label_map') or {})} map, "
              f"{len(patch.get('rename') or {})} rename, "
              f"{len(patch.get('generic') or [])} forced generic")
    unknown = [l for l in all_labels if l not in SPECIAL
               and not any(l in c["labels"] for c in chars)]

    out = {
        "characters": chars,
        "special_labels": sorted(SPECIAL),
        "label_map": label_map,
        "unsafe_labels": sorted(set(unsafe)),
        "_meta": {"volume": args.volume, "unknown_labels": unknown},
    }
    (WORK / f"vol{args.volume}" / "registry.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"vol{args.volume}: {len(chars)} entities, {len(label_map)} safe aliases, "
          f"{len(set(unsafe))} unsafe labels, {len(unknown)} unknown")
    for c in chars:
        star = "*" if c["generic"] else " "
        print(f" {star}{c['id']} {c['canonical']:<14} x{c['count']:<4} "
              f"labels={c['labels'][:5]}")
    if unknown:
        print("  UNKNOWN LABELS:", unknown)


if __name__ == "__main__":
    main()
