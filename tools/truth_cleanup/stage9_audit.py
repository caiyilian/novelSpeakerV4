"""Stage 9: independent sample audit of answers_v2 (scene-cluster sampling).

A fresh blind pass by a different model family (deepseek) over whole scenes.
Scenes are sampled (not isolated quotes) so each request has real context.
Changed items are over-sampled; agreement is reported per stratum and weighted
back to the volume, and every disagreement is printed for human adjudication.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines, render_scene, scene_of
from labels import resolve_label
from sens_client import chat, parse_pipe_lines

WORK = ROOT / "work"


def load_final(volume: int) -> dict[int, dict]:
    path = WORK / f"vol{volume}" / "final_decisions.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["d"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--n", type=int, default=140, help="target audited quotes")
    ap.add_argument("--changed-scenes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    scenes = json.loads((WORK / f"vol{args.volume}" / "scenes.json").read_text(encoding="utf-8"))
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))
    final = load_final(args.volume)

    who = scene_of(scenes)
    by_scene: dict[int, list[dict]] = defaultdict(list)
    for r in recs:
        by_scene[who[r["d"]]].append(r)
    changed = {d for d, r in final.items()
               if r.get("final") and r["final"] != r.get("v1_canon")}

    rng = random.Random(args.seed)
    scene_changed = {i: sum(1 for r in rows if r["d"] in changed) for i, rows in by_scene.items()}
    with_changes = [i for i, c in scene_changed.items() if c]
    pick = rng.sample(with_changes, min(args.changed_scenes, len(with_changes)))
    pool = [i for i in by_scene if i not in pick]
    total = sum(len(by_scene[i]) for i in pick)
    rng.shuffle(pool)
    for i in pool:
        if total >= args.n:
            break
        pick.append(i)
        total += len(by_scene[i])
    targets = sorted(r["d"] for i in pick for r in by_scene[i])

    def run_scene(scene_idx: int):
        seg = scenes[scene_idx]
        text, d_ids = render_scene(lines, recs, seg, pad=12)
        msgs = prompts.blind_messages(text, d_ids, registry)
        budget = 16000
        for _ in range(2):
            out, usage = chat(args.model, msgs, max_tokens=budget, temperature=0.0,
                              timeout=900, tag=f"vol{args.volume}-audit9-{seg['scene_id']}")
            if usage.get("_finish_reason") != "length":
                break
            budget *= 2
        rows = {}
        for parts in parse_pipe_lines(out, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            rows[int(parts[0][1:])] = parts[1].strip()
        return [{"d": d, "label": rows.get(d)} for d in d_ids]

    with ThreadPoolExecutor(max_workers=5) as pool_ex:
        blocks = list(pool_ex.map(run_scene, pick))
    audit = {r["d"]: r["label"] for block in blocks for r in block}

    def same(fresh: str | None, gold: str) -> bool:
        if not fresh:
            return False
        f = resolve_label(fresh, registry) or fresh
        return f == gold

    rows = []
    for d in targets:
        gold = final.get(d, {}).get("final")
        if not gold or d not in audit:
            continue
        rows.append({"d": d, "gold": gold, "fresh": audit.get(d),
                     "changed": d in changed, "ok": same(audit.get(d), gold),
                     "quote": recs[d - 1]["quote"], "line": recs[d - 1]["line"]})

    def stats(sub):
        n = len(sub)
        if not n:
            return None
        ok = sum(1 for r in sub if r["ok"])
        return n, ok, n - ok, round(100 * ok / n, 2)

    ch = stats([r for r in rows if r["changed"]])
    un = stats([r for r in rows if not r["changed"]])
    n_ch, n_un = len(changed), len(recs) - len(changed)
    w_ch, w_un = n_ch / len(recs), n_un / len(recs)
    resid = 0.0
    if ch:
        resid += w_ch * (100 - ch[3])
    if un:
        resid += w_un * (100 - un[3])

    print(f"vol{args.volume} sample audit with {args.model}")
    print(f"  scenes={len(pick)} audited={len(rows)} "
          f"(changed={ch[0] if ch else 0}, unchanged={un[0] if un else 0})")
    if ch:
        print(f"  changed   : agree {ch[1]}/{ch[0]} = {ch[3]}%")
    if un:
        print(f"  unchanged : agree {un[1]}/{un[0]} = {un[3]}%")
    print(f"  weighted disagreement estimate: {resid:.2f}%")

    diff = [r for r in rows if not r["ok"]]
    print(f"  disagreements={len(diff)} (need human adjudication):")
    for r in diff:
        print(f"   D{r['d']} L{r['line']} v2={r['gold']} fresh={r['fresh']} "
              f"[{'changed' if r['changed'] else 'unchanged'}] | {r['quote'][:34]}")

    (WORK / f"vol{args.volume}" / "sample_audit.json").write_text(
        json.dumps({"volume": args.volume, "model": args.model, "scenes": pick,
                    "stats": {"changed": ch, "unchanged": un,
                              "weighted_disagreement": round(resid, 2)},
                    "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
