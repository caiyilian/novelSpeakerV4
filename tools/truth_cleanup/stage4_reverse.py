"""Stage 4: reverse enumeration — list each character's lines in a scene.

Different task decomposition from stage 2 (per-character instead of per-quote),
so its errors are less correlated with the forward blind pass.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines, render_scene
from sens_client import chat, parse_pipe_lines

WORK = ROOT / "work"
LOCK = threading.Lock()
D_RE = re.compile(r"D(\d+)")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_scene(volume: int, model: str, lines: list[str], recs: list[dict],
              seg: dict, registry: dict) -> dict:
    text, d_ids = render_scene(lines, recs, seg, pad=20)
    messages = prompts.reverse_messages(text, d_ids, registry)
    started = time.time()
    out, usage = chat(model, messages, max_tokens=8000, temperature=0.0,
                      timeout=900, tag=f"vol{volume}-reverse-{seg['scene_id']}")
    claims: dict[int, list[str]] = {}
    for parts in parse_pipe_lines(out, min_fields=2):
        lab = parts[0].strip().rstrip("?")
        for num in D_RE.findall(parts[1]):
            d = int(num)
            if not (seg["d_start"] <= d <= seg["d_end"]):
                continue
            claims.setdefault(d, [])
            if lab not in claims[d]:
                claims[d].append(lab)
    unclaimed = [d for d in d_ids if d not in claims]
    multi = {d: labs for d, labs in claims.items() if len(labs) > 1}
    return {
        "scene_id": seg["scene_id"],
        "claims": {str(k): v for k, v in claims.items()},
        "unclaimed": unclaimed,
        "multi": {str(k): v for k, v in multi.items()},
        "elapsed": round(time.time() - started, 1),
        "finish": usage.get("_finish_reason"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    scenes = json.loads((WORK / f"vol{args.volume}" / "scenes.json").read_text(encoding="utf-8"))
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))

    out_path = WORK / f"vol{args.volume}" / f"reverse_{args.model}.jsonl"
    done = {r["scene_id"] for r in load_jsonl(out_path)}
    todo = [s for s in scenes if s["scene_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"vol{args.volume}: running {len(todo)} scenes with {args.model}")

    total_unclaimed = total_multi = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run_scene, args.volume, args.model, lines, recs, s, registry): s
                   for s in todo}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                res = f.result()
            except Exception as exc:
                print(f"  [ERR] {exc}")
                continue
            with LOCK:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            total_unclaimed += len(res["unclaimed"])
            total_multi += len(res["multi"])
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} unclaimed={total_unclaimed} multi={total_multi}",
                      flush=True)

    print(f"done: unclaimed={total_unclaimed} multi={total_multi}")


if __name__ == "__main__":
    main()
