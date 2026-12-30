"""Merge the independent signals into per-quote decisions.

Signals:
  blind   — scene-level, answers hidden (stage 2)
  audit   — answer-aware error finding (stage 3)
  reverse — per-character enumeration (stage 4)
  v1      — current answer
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import evidence_gate
from dataset import ROOT, build_records, read_lines
from labels import canon, is_generic, resolve_label

WORK = ROOT / "work"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--blind-model", default="sensenova-6.9-flash")
    ap.add_argument("--audit-model", default="deepseek-flash")
    ap.add_argument("--reverse-model", default="sensenova-6.9-flash")
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))
    scenes = json.loads((WORK / f"vol{args.volume}" / "scenes.json").read_text(encoding="utf-8"))
    scene_range = {s["scene_id"]: (s["raw_start"], s["raw_end"]) for s in scenes}

    blind = {}
    for s in load_jsonl(WORK / f"vol{args.volume}" / f"blind_{args.blind_model}.jsonl"):
        lo, hi = scene_range.get(s["scene_id"], (0, 0))
        for r in s["rows"]:
            blind[r["d"]] = {**r, "scene_lo": lo, "scene_hi": hi}

    audit = {}
    for s in load_jsonl(WORK / f"vol{args.volume}" / f"audit_{args.audit_model}.jsonl"):
        lo, hi = scene_range.get(s["scene_id"], (0, 0))
        for r in s["rows"]:
            audit[r["d"]] = {**r, "scene_lo": lo, "scene_hi": hi}

    reverse = {}
    for s in load_jsonl(WORK / f"vol{args.volume}" / f"reverse_{args.reverse_model}.jsonl"):
        for d, labs in s["claims"].items():
            reverse[int(d)] = labs

    decisions, queue = [], []
    stats = collections.Counter()

    for r in recs:
        d = r["d"]
        raw = r["v1"]
        parts = [p.strip() for p in raw.split("|") if p.strip()]
        mapped = [resolve_label(p, registry) or p for p in parts]
        distinct = []
        for m in mapped:
            if m not in distinct:
                distinct.append(m)
        v1c = canon(raw, registry)
        v1_ambig = len(distinct) > 1

        b = blind.get(d, {})
        bl = resolve_label(b.get("label", ""), registry)
        a = audit.get(d, {})
        al = resolve_label(a.get("label", ""), registry)
        rev = [resolve_label(x, registry) or x for x in reverse.get(d, [])]

        rec = {
            "d": d, "line": r["line"], "quote": r["quote"], "v1": raw,
            "v1_canon": v1c, "v1_ambig": v1_ambig,
            "blind": bl, "blind_ev": b.get("evidence"), "blind_why": b.get("why", ""),
            "audit": al, "audit_ev": a.get("evidence"), "audit_why": a.get("why", ""),
            "reverse": rev,
            "decision": "", "final": "", "reason": "", "evidence": None,
        }

        def queue_it(reason: str) -> None:
            rec["decision"] = "arbiter"
            rec["reason"] = reason
            stats["arbiter"] += 1
            queue.append(rec)

        def change_to(lab: str, ev: int | None, reason: str, src: dict) -> None:
            ok, gate = evidence_gate.check(
                d=d, quote_line=r["line"], label=lab, ev=ev, lines=lines,
                registry=registry, scene_lo=src.get("scene_lo", 0), scene_hi=src.get("scene_hi", 0),
            )
            if ok:
                rec.update(decision="change", final=lab, evidence=ev, reason=reason)
                stats["change"] += 1
            else:
                queue_it(f"evidence_gate:{gate}")

        # ---- decision tree -------------------------------------------------
        if bl is None and al is None:
            rec.update(decision="keep", final=v1c, reason="no_signal")
            stats["keep_no_signal"] += 1
        elif v1_ambig and bl is None:
            queue_it("v1_ambiguous_no_blind")
        elif bl is not None and bl == v1c:
            if al and al != v1c:
                queue_it("blind_agrees_v1_audit_disagrees")
            else:
                rec.update(decision="keep", final=v1c, reason="blind_agrees")
                stats["keep_agreed"] += 1
        else:
            # blind differs from v1.
            # NOTE: blind (S2) and reverse (S4) use the SAME model family, so
            # their agreement is NOT two independent votes (a real failure was
            # observed on D1 of vol1).  Only a different-family vote (audit)
            # can promote a change automatically; everything else arbitrates.
            if al == bl and bl is not None:
                change_to(bl, b.get("evidence"), "blind+audit_agree", b)
            elif al and al not in (bl, v1c):
                queue_it("three_way")
            else:
                queue_it("blind_vs_v1")

        decisions.append(rec)

    out_dir = WORK / f"vol{args.volume}"
    with (out_dir / "decisions.jsonl").open("w", encoding="utf-8") as fh:
        for rec in decisions:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "arbiter_queue.jsonl").open("w", encoding="utf-8") as fh:
        for rec in queue:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"vol{args.volume}: {dict(stats)} total={len(decisions)}")
    print("  reasons:", dict(collections.Counter(q['reason'] for q in queue).most_common()))
    print("  v1 ambiguous:", sum(1 for r in decisions if r["v1_ambig"]))
    print("  v1 multi:", sum(1 for r in decisions if "|" in r["v1"]))


if __name__ == "__main__":
    main()
