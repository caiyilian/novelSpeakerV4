"""Stage 1b: resolve the existing label inventory into entity groups.

Label discovery from the full text (stage 1) gives names and aliases, but the
working set of answers is much smaller.  This stage asks one model to group
every label that actually occurs in the answers, so the registry is anchored
to the labels we must rewrite.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines
from sens_client import chat, extract_json

WORK = ROOT / "work"
SPECIAL = {"无人称引语", "非人物发声", "非人物"}


def inventory(recs: list[dict], lines: list[str], samples: int = 3) -> list[dict]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        for lab in [p.strip() for p in r["v1"].split("|") if p.strip()]:
            by_label[lab].append(r)
    out = []
    for lab, rows in sorted(by_label.items(), key=lambda kv: -len(kv[1])):
        if lab in SPECIAL:
            continue
        picks = rows[:1] + rows[len(rows) // 2:len(rows) // 2 + 1] + rows[-1:]
        seen, sample_text = set(), []
        for r in picks:
            if r["d"] in seen:
                continue
            seen.add(r["d"])
            lo, hi = max(1, r["line"] - 3), min(len(lines), r["line"] + 3)
            ctx = "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))
            sample_text.append(f"  [D{r['d']}] {ctx}")
        out.append({"label": lab, "count": len(rows),
                    "first_line": rows[0]["line"], "last_line": rows[-1]["line"],
                    "samples": sample_text})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    inv = inventory(recs, lines)
    preferred_path = WORK / "global_canon.json"
    preferred = json.loads(preferred_path.read_text(encoding="utf-8")) if preferred_path.exists() else []
    block = "\n\n".join(
        f"标签：{it['label']}（出现{it['count']}次，行{it['first_line']}–{it['last_line']}）\n"
        + "\n".join(it["samples"])
        for it in inv
    )

    messages = prompts.label_group_messages(block, [it["label"] for it in inv], preferred)
    text, usage = chat(args.model, messages, max_tokens=16000, temperature=0.0,
                       timeout=600, tag=f"vol{args.volume}-labelmap")
    data = extract_json(text)
    groups = data.get("groups", [])

    covered = []
    for g in groups:
        covered.extend(g.get("labels", []))
    missing = [l for l in (it["label"] for it in inv) if l not in covered]
    dup = [l for l, n in Counter(covered).items() if n > 1]
    unknown = [l for l in covered if l not in {it["label"] for it in inv}]
    print(f"vol{args.volume}: labels={len(inv)} groups={len(groups)} "
          f"missing={len(missing)} dup={len(dup)} unknown={len(unknown)}")
    if missing:
        print("  MISSING:", missing)
    if dup:
        print("  DUP:", dup)
    if unknown:
        print("  UNKNOWN:", unknown)

    out = {"groups": groups,
           "_meta": {"model": args.model, "usage": usage,
                     "prompt_version": prompts.PROMPT_VERSION,
                     "missing": missing, "dup": dup}}
    path = WORK / f"vol{args.volume}" / "label_groups.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / f"vol{args.volume}" / "label_groups_raw.txt").write_text(text, encoding="utf-8")

    for g in groups:
        print(f"  {g.get('canonical',''):<16} <- {g.get('labels', [])}"
              + (f"  [{g.get('note')}]" if g.get("note") else ""))


if __name__ == "__main__":
    main()
