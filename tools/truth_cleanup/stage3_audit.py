"""Stage 3: answer-aware audit — find attribution errors, ignore wording."""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines, render_scene
from labels import canon
from sens_client import chat, parse_pipe_lines

WORK = ROOT / "work"
LOCK = threading.Lock()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_scene(volume: int, model: str, lines: list[str], recs: list[dict],
              seg: dict, registry: dict) -> dict:
    text, d_ids = render_scene(lines, recs, seg, pad=20)
    pairs = [(d, canon(recs[d - 1]["v1"], registry)) for d in d_ids]
    messages = prompts.audit_messages(text, pairs)
    started = time.time()
    out, usage = chat(model, messages, max_tokens=8000, temperature=0.0,
                      timeout=900, tag=f"vol{volume}-audit-{seg['scene_id']}")
    rows = []
    if out.strip().upper() != "OK":
        for parts in parse_pipe_lines(out, min_fields=3):
            m = parts[0].strip()
            if not m.upper().startswith("D"):
                continue
            try:
                d = int(m[1:])
            except ValueError:
                continue
            if not (seg["d_start"] <= d <= seg["d_end"]):
                continue
            ev = parts[2].strip().lstrip("L") if len(parts) > 2 else ""
            rows.append({
                "d": d, "label": parts[1].strip(),
                "evidence": int(ev) if ev.isdigit() else None,
                "why": parts[3].strip() if len(parts) > 3 else "",
            })
    return {"scene_id": seg["scene_id"], "rows": rows,
            "elapsed": round(time.time() - started, 1),
            "finish": usage.get("_finish_reason"),
            "raw_head": out[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    scenes = json.loads((WORK / f"vol{args.volume}" / "scenes.json").read_text(encoding="utf-8"))
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))

    out_path = WORK / f"vol{args.volume}" / f"audit_{args.model}.jsonl"
    done = {r["scene_id"] for r in load_jsonl(out_path)}
    todo = [s for s in scenes if s["scene_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"vol{args.volume}: {len(scenes)} scenes, running {len(todo)} with {args.model}")

    total = 0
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
            total += len(res["rows"])
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} scenes, flags={total}", flush=True)

    all_rows = [r for s in load_jsonl(out_path) for r in s["rows"]]
    print(f"done: {len(all_rows)} flagged items")
    for r in all_rows[:10]:
        print("   D%d -> %s (L%s) %s" % (r["d"], r["label"], r["evidence"], r["why"]))


if __name__ == "__main__":
    main()
