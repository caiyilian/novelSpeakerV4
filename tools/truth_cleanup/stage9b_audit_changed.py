"""Stage 9b: exhaustive audit of the *changed* layer (all volumes, all rows).

The earlier stage9 sampled scenes; that leaves the changed layer with only 84
observations across five volumes (7.1% ± 3–15%).  Changed rows are few
(166 overall) and small, so we can afford to audit **every single one** with a
fresh blind pass on the surrounding scene, using a different model family, and
then adjudicate every disagreement by hand.

Output: work/volN/changed_audit.json  (one record per changed row)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parents[1]  # repo root (this file lives in tools/truth_cleanup)
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))

import prompts  # noqa: E402
from dataset import build_records, read_lines, render_scene, scene_of  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = ROOT / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--workers", type=int, default=5)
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

    changed = {d: r for d, r in final.items()
               if r.get("final") and r["final"] != r.get("v1_canon")}
    who = scene_of(scenes)
    scene_ids = sorted({who[d] for d in changed})
    print(f"vol{vol}: changed rows={len(changed)}, scenes to audit={len(scene_ids)}")

    def run_scene(idx: int) -> list[dict]:
        seg = scenes[idx]
        text, d_ids = render_scene(lines, recs, seg, pad=12)
        msgs = prompts.blind_messages(text, d_ids, registry)
        budget = 16000
        for _ in range(2):
            out, usage = chat(args.model, msgs, max_tokens=budget, temperature=0.0,
                              timeout=900, tag=f"vol{vol}-audit9b-{seg['scene_id']}")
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
        return [{"d": d, "fresh": rows.get(d)} for d in d_ids if d in changed]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(run_scene, scene_ids))
    fresh = {r["d"]: r["fresh"] for block in blocks for r in block}

    audit = []
    disagree = 0
    for d, r in sorted(changed.items()):
        got = fresh.get(d)
        canon = resolve_label(got, registry) if got else None
        ok = (canon == r["final"]) if got else None
        rec = {"d": d, "line": r["line"], "quote": r["quote"],
               "v1": r["v1"], "v2": r["final"], "fresh": got,
               "fresh_canon": canon, "agree": ok, "source": r.get("source")}
        audit.append(rec)
        if ok is False:
            disagree += 1
    out = WORK / f"vol{vol}" / "changed_audit.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    missing = sum(1 for a in audit if a["agree"] is None)
    print(f"vol{vol}: audited={len(audit)} missing={missing} disagree={disagree} "
          f"({100*disagree/max(len(audit)-missing,1):.1f}%)")


if __name__ == "__main__":
    main()
