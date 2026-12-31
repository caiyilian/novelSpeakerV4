"""Stage 9c: audit the *unchanged* layer.

The changed layer is now fully hand-checked (165 rows).  Everything else —
6844 rows — was inherited from v1 and only sampled (1189 rows, 12 errors).
To know the real residual of the ground truth we need a larger, unbiased look.

This pass samples whole scenes (so context is intact), runs a blind pass with a
different model family, and writes one record per audited row.  Disagreements
are *suspects*: they must each be adjudicated against the source text.

Usage:
  python stage9c_audit_unchanged.py --volume 2 --scenes 12 --seed 1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parents[1]
sys.path.insert(0, str(ANN))

import prompts  # noqa: E402
from dataset import build_records, read_lines, render_scene, scene_of  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = ROOT / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--scenes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(ROOT / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    scenes = json.loads((WORK / f"vol{vol}" / "scenes.json").read_text(encoding="utf-8"))
    registry = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    final = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            final[r["d"]] = r

    changed = {d for d, r in final.items()
               if r.get("final") and r["final"] != r.get("v1_canon")}
    who = scene_of(scenes)
    pick = [i for i in range(len(scenes)) if any(who[d] == i and d not in changed for d in final)]
    rng = random.Random(args.seed)
    rng.shuffle(pick)
    pick = sorted(pick[:args.scenes])
    targets = {r["d"] for r in recs if who[r["d"]] in pick and r["d"] not in changed}
    print(f"vol{vol}: scenes={len(pick)} target rows={len(targets)}")

    def run_scene(idx: int):
        seg = scenes[idx]
        text, d_ids = render_scene(lines, recs, seg, pad=12)
        msgs = prompts.blind_messages(text, d_ids, registry)
        budget = 16000
        for _ in range(2):
            out, usage = chat(args.model, msgs, max_tokens=budget, temperature=0.0,
                              timeout=900, tag=f"vol{vol}-audit9c-{seg['scene_id']}")
            if usage.get("_finish_reason") != "length":
                break
            budget *= 2
        rows = {}
        for parts in parse_pipe_lines(out, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            try:
                rows[int(parts[0][1:])] = parts[1].strip()
            except ValueError:
                pass
        return [{"d": d, "fresh": rows.get(d)} for d in d_ids if d in targets]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(run_scene, pick))
    fresh = {r["d"]: r["fresh"] for block in blocks for r in block}

    audit, disagree = [], 0
    for d in sorted(targets):
        r = final[d]
        got = fresh.get(d)
        canon = resolve_label(got, registry) if got else None
        ok = (canon == r["final"]) if got else None
        audit.append({"d": d, "line": r["line"], "quote": r["quote"], "v2": r["final"],
                      "fresh": got, "fresh_canon": canon, "agree": ok})
        if ok is False:
            disagree += 1
    out = WORK / f"vol{vol}" / f"unchanged_audit_s{args.seed}.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(1 for a in audit if a["agree"] is not None)
    print(f"vol{vol}: audited={n} missing={len(audit)-n} disagree={disagree} "
          f"({100*disagree/max(n,1):.1f}%)")


if __name__ == "__main__":
    main()
