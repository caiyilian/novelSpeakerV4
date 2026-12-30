"""Stage 8: emit answers_v2 (single label per quote) + changelog."""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from dataset import ROOT, answer_labels, build_records
from labels import canon

WORK = ROOT / "work"
MARK_RE = re.compile(r"【([^】]+)】")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    out_dir = WORK / f"vol{args.volume}"
    registry = json.loads((out_dir / "registry.json").read_text(encoding="utf-8"))
    recs = build_records(args.volume)

    final_by_d = {r["d"]: r for r in load_jsonl(out_dir / "final_decisions.jsonl")}
    def ids(path: Path) -> set[int]:
        if not path.exists():
            return set()
        data = json.loads(path.read_text(encoding="utf-8"))
        return {r["d"] for r in data}
    unresolved = ids(out_dir / "unresolved.json")
    ambiguous = ids(out_dir / "ambiguity.json")

    finals, log = [], []
    for r in recs:
        f = final_by_d.get(r["d"])
        if f and f.get("final"):
            lab, src, ev = f["final"], f.get("source", ""), f.get("evidence")
        else:
            lab, src, ev = canon(r["v1"], registry), "fallback_v1", None
        if r["d"] in unresolved:
            src = "unresolved_keep_v1"
        if r["d"] in ambiguous:
            src = "ambiguous_keep_v1"
        finals.append(lab)
        v1c = canon(r["v1"], registry)
        if lab != v1c:
            log.append({"volume": args.volume, "d": r["d"], "line": r["line"],
                        "old": r["v1"], "new": lab, "source": src, "evidence": ev,
                        "quote": r["quote"]})
        elif "|" in r["v1"] or r["v1"] != lab:
            log.append({"volume": args.volume, "d": r["d"], "line": r["line"],
                        "old": r["v1"], "new": lab, "source": "form_only",
                        "evidence": None, "quote": r["quote"]})

    text = (vdir / "answers.txt").read_text(encoding="utf-8-sig")
    if len(MARK_RE.findall(text)) != len(finals):
        raise SystemExit("marker count mismatch")
    counter = {"i": 0}

    def repl(m):
        i = counter["i"]
        counter["i"] += 1
        return f"【{finals[i]}】"

    new_text = MARK_RE.sub(repl, text)

    if args.write:
        dst = WORK / "answers_v2"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / f"volume{args.volume}_answers.txt").write_text(new_text, encoding="utf-8")
        log_path = WORK / f"changelog_vol{args.volume}.jsonl"
        with log_path.open("w", encoding="utf-8") as fh:
            for item in log:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        # rebuild the combined changelog from per-volume files (no duplicates)
        combined = []
        for f in sorted(WORK.glob("changelog_vol*.jsonl"),
                        key=lambda p: int(re.search(r"vol(\d+)", p.name).group(1))):
            combined.extend(f.read_text(encoding="utf-8").splitlines())
        (WORK / "changelog.jsonl").write_text("\n".join(combined) + "\n", encoding="utf-8")

    changes = [x for x in log if x["source"] != "form_only"]
    forms = [x for x in log if x["source"] == "form_only"]
    print(f"vol{args.volume}: quotes={len(finals)} attribution_changes={len(changes)} "
          f"form_only={len(forms)} unresolved={len(unresolved)} ambiguous={len(ambiguous)}")
    print("  change sources:", dict(collections.Counter(x["source"] for x in changes).most_common()))
    print("  sample changes:")
    for x in changes[:12]:
        print(f"   D{x['d']} {x['old']} -> {x['new']} (L{x['evidence']}) [{x['source']}]")
    if args.write:
        print(f"  wrote {WORK / 'answers_v2' / f'volume{args.volume}_answers.txt'}")


if __name__ == "__main__":
    main()
