"""Stage 9: independent sample audit of answers_v2.

A fresh blind pass by a different model family (deepseek) over a stratified
sample.  Disagreements are suspects, not verdicts — they are printed with
context for human adjudication.
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines, render_scene, scene_of
from sens_client import chat, parse_pipe_lines

WORK = ROOT / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    scenes = json.loads((WORK / f"vol{args.volume}" / "scenes.json").read_text(encoding="utf-8"))
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))
    final = {}
    for line in (WORK / f"vol{args.volume}" / "final_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            final[r["d"]] = r

    who = scene_of(scenes)
    by_scene: dict[int, list[dict]] = {}
    for r in recs:
        by_scene.setdefault(who[r["d"]], []).append(r)

    changed = [d for d, r in final.items() if r.get("final") and r["final"] != r.get("v1_canon")]
    rng = random.Random(args.seed)
    sample = set(rng.sample(changed, min(len(changed), max(1, args.n // 3))))
    rest = [r["d"] for r in recs if r["d"] not in sample]
    sample |= set(rng.sample(rest, min(len(rest), max(0, args.n - len(sample)))))
    targets = sorted(sample)

    scene_ids = sorted({who[d] for d in targets})

    def run_scene(scene_idx: int):
        seg = scenes[scene_idx]
        text, d_ids = render_scene(lines, recs, seg, pad=10)
        msgs = prompts.blind_messages(text, d_ids, registry)
        out, _ = chat(args.model, msgs, max_tokens=12000, temperature=0.0,
                      timeout=900, tag=f"vol{args.volume}-audit9-{seg['scene_id']}")
        rows = {}
        for parts in parse_pipe_lines(out, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            rows[int(parts[0][1:])] = parts[1].strip()
        return [{"d": d, "label": rows.get(d)} for d in d_ids if d in sample]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(run_scene, scene_ids))
    audit = {r["d"]: r["label"] for block in results for r in block}

    agree, diff = 0, []
    for d in targets:
        gold = final.get(d, {}).get("final")
        got = audit.get(d)
        if got is None or gold is None:
            continue
        if got == gold:
            agree += 1
        else:
            diff.append({"d": d, "v2": gold, "fresh": got, "quote": recs[d - 1]["quote"],
                         "line": recs[d - 1]["line"],
                         "source": final.get(d, {}).get("source")})

    total = len([d for d in targets if audit.get(d) is not None])
    print(f"vol{args.volume}: sample={total} agree={agree} "
          f"({100*agree/max(total,1):.1f}%) disagreements={len(diff)}")
    for x in diff:
        print(f"  D{x['d']} L{x['line']} v2={x['v2']} fresh={x['fresh']} [{x['source']}] | {x['quote'][:36]}")
    (WORK / f"vol{args.volume}" / "sample_audit.json").write_text(
        json.dumps(diff, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
