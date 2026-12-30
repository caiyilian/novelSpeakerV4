"""Resolve two arbiter verdicts into final per-quote decisions."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import evidence_gate
import meta_guard
from dataset import ROOT, build_records, read_lines
from labels import canon

WORK = ROOT / "work"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def clean_label(lab: str, registry: dict) -> str | None:
    """Arbiters sometimes append an explanation to the label field."""
    from labels import resolve_label
    lab = (lab or "").strip()
    for sep in ("：", ":", "（", "(", " "):
        if sep in lab:
            head = lab.split(sep, 1)[0].strip()
            if resolve_label(head, registry):
                return resolve_label(head, registry)
    return resolve_label(lab, registry)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["sensenova-6.9-flash", "deepseek-flash"])
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    out_dir = WORK / f"vol{args.volume}"
    decisions = {r["d"]: r for r in load_jsonl(out_dir / "decisions.jsonl")}
    queue = {r["d"]: r for r in load_jsonl(out_dir / "arbiter_queue.jsonl")}
    registry = json.loads((out_dir / "registry.json").read_text(encoding="utf-8"))
    ov_path = Path(__file__).resolve().parent / "overrides" / f"vol{args.volume}.json"
    overrides = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path.exists() else {}
    verdicts = {m: {r["d"]: r for r in load_jsonl(out_dir / f"arbiter_{m}.jsonl")} for m in args.models}

    final, ambiguous, unresolved = [], [], []
    stats = collections.Counter()

    for rec in recs:
        d = rec["d"]
        base = decisions.get(d) or {}
        ov = overrides.get(str(d))
        if isinstance(ov, dict) and ov.get("label"):
            final.append({**base, "d": d, "line": rec["line"], "quote": rec["quote"],
                          "v1": rec["v1"], "final": ov["label"],
                          "source": "manual_override", "evidence": None,
                          "why": ov.get("why", "")})
            stats["manual_override"] += 1
            continue
        if base.get("decision") == "change":
            target = base["final"]
            if meta_guard.is_meta(rec["quote"], rec["line"], lines) and target != "无人称引语":
                final.append({**base, "final": base["v1_canon"], "source": "meta_guard_keep_v1"})
                stats["meta_guard"] += 1
                continue
            final.append({**base, "final": target, "source": base["reason"]})
            stats["kept_change"] += 1
            continue
        if base.get("decision") == "keep":
            final.append({**base, "final": base["v1_canon"], "source": base["reason"]})
            stats["kept_v1"] += 1
            continue

        # arbiter
        vs = [(m, verdicts[m].get(d)) for m in args.models]
        if not all(v for _, v in vs):
            unresolved.append({**queue.get(d, {}), "reason": "missing_verdict"})
            continue
        labels = [clean_label(v.get("label"), registry) for _, v in vs]
        if all(l == "AMBIGUOUS" for l in labels) or "AMBIGUOUS" in labels:
            ambiguous.append({
                "d": d, "quote": rec["quote"], "line": rec["line"], "v1": rec["v1"],
                "votes": [{"model": m, "label": v.get("label"), "why": v.get("why")} for m, v in vs],
            })
            stats["ambiguous"] += 1
            continue
        if len(set(labels)) != 1 or labels[0] is None:
            # Third-vote tie-break: the existing answer + one arbiter agreeing
            # with it is a 2:1 majority.  Only a genuine 1:1:1 (both arbiters
            # propose *different* non-v1 labels) needs human adjudication.
            v1c = (queue.get(d, {}) or {}).get("v1_canon")
            if labels.count(v1c) == 1 and labels.count(None) == 0:
                final.append({**queue.get(d, {}), "d": d, "line": rec["line"],
                              "v1": rec["v1"], "decision": "keep", "final": v1c,
                              "source": "split_v1_tiebreak", "evidence": None})
                stats["split_v1_tiebreak"] += 1
                continue
            unresolved.append({
                **queue.get(d, {}),
                "reason": "arbiter_split" if len(set(labels)) != 1 else "unmapped_label",
                "votes": [{"model": m, "label": v.get("label"), "why": v.get("why"),
                           "evidence": v.get("evidence")} for m, v in vs],
            })
            stats["split"] += 1
            continue

        lab = labels[0]
        if meta_guard.is_meta(rec["quote"], rec["line"], lines) and lab != "无人称引语":
            keep = (queue.get(d, {}) or {}).get("v1_canon") or canon(rec["v1"], registry)
            final.append({**queue.get(d, {}), "d": d, "line": rec["line"],
                          "v1": rec["v1"], "decision": "keep", "final": keep,
                          "source": "meta_guard_keep_v1", "evidence": None})
            stats["meta_guard"] += 1
            continue
        src = queue.get(d, {})
        ev = next((v.get("evidence") for _, v in vs if v.get("evidence")), None)
        ok, gate = evidence_gate.check(
            d=d, quote_line=rec["line"], label=lab, ev=ev, lines=lines,
            registry=registry, scene_lo=src.get("scene_lo", 0), scene_hi=src.get("scene_hi", 0),
        )
        if not ok:
            # Two independent arbiters agreeing at high confidence is a stronger
            # signal than "the cited line contains the name": unattributed
            # exchange openings legitimately have no name on any nearby line.
            near = ev is not None and 1 <= ev <= len(lines) and abs(ev - rec["line"]) <= 8
            conf = min(int(str(v.get("confidence") or 0).strip()[:1] or 0) for _, v in vs)
            ctx_hit = any(
                n and n in lines[k - 1]
                for k in range(max(1, rec["line"] - 5), min(len(lines), rec["line"] + 5) + 1)
                for n in ([lab] if lab != "无人称引语" else [])
            )
            if near and conf >= 4 and (ctx_hit or lab == "无人称引语"):
                ok, gate = True, "context_support"
            else:
                unresolved.append({**src, "reason": f"evidence_gate:{gate}",
                                   "votes": [{"model": m, "label": v.get("label")} for m, v in vs]})
                stats["gate_fail"] += 1
                continue
        final.append({
            **src, "decision": "arbiter", "final": lab, "evidence": ev,
            "source": "two_arbiters_agree" + ("_context" if gate == "context_support" else ""),
            "votes": [v.get("label") for _, v in vs],
        })
        stats["arbiter_change" if lab != src.get("v1_canon") else "arbiter_keep"] += 1

    with (out_dir / "final_decisions.jsonl").open("w", encoding="utf-8") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "ambiguity.json").write_text(
        json.dumps(ambiguous, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "unresolved.json").write_text(
        json.dumps(unresolved, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"vol{args.volume}: {dict(stats)}")
    print(f"  final={len(final)} ambiguity={len(ambiguous)} unresolved={len(unresolved)}")
    counts = collections.Counter(r["final"] for r in final)
    print("  labels:", dict(counts.most_common(12)))


if __name__ == "__main__":
    main()
