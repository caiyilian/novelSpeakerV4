"""Stage 5: arbitrate queued disagreements with two models."""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import prompts
from dataset import ROOT, build_records, read_lines
from labels import resolve_label
from sens_client import chat, parse_pipe_lines

WORK = ROOT / "work"
LOCK = threading.Lock()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def context(lines: list[str], quote_line: int, radius: int = 28) -> str:
    lo, hi = max(1, quote_line - radius), min(len(lines), quote_line + radius)
    return "\n".join(
        (">> " if k == quote_line else "") + f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1)
    )


def run_item(volume: int, model: str, rec: dict, lines: list[str], registry: dict) -> dict:
    cands, seen = [], set()
    for lab, why in [
        (rec["v1_canon"], "现有答案"),
        (rec.get("blind"), f"盲标独立判断：{rec.get('blind_why') or '未给理由'}"),
        (rec.get("audit"), f"对照校对：{rec.get('audit_why') or '未给理由'}"),
    ]:
        if lab and lab not in seen:
            seen.add(lab)
            cands.append((lab, why))
    rev = [x for x in rec.get("reverse", []) if x]
    if rev:
        cands.append(("／".join(sorted(set(rev))), "按角色枚举的结果"))

    messages = prompts.arbiter_messages(
        rec["d"], context(lines, rec["line"]), cands, registry
    )
    started = time.time()
    out, usage = chat(model, messages, max_tokens=12000, temperature=0.0,
                      timeout=900, tag=f"vol{volume}-arbiter-D{rec['d']}")
    lab, ev, conf, why = None, None, None, ""
    for parts in parse_pipe_lines(out, min_fields=3):
        if not parts[0].upper().startswith("D"):
            continue
        lab = parts[1].strip()
        ev_s = parts[2].strip().lstrip("L")
        ev = int(ev_s) if ev_s.isdigit() else None
        conf = parts[3].strip() if len(parts) > 3 else None
        why = parts[4].strip() if len(parts) > 4 else ""
        break
    return {
        "d": rec["d"], "label": lab,
        "canonical": resolve_label(lab or "", registry),
        "evidence": ev, "confidence": conf, "why": why,
        "elapsed": round(time.time() - started, 1),
        "finish": usage.get("_finish_reason"), "raw": out[:300],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / f"data/volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))
    queue = load_jsonl(WORK / f"vol{args.volume}" / "arbiter_queue.jsonl")
    out_path = WORK / f"vol{args.volume}" / f"arbiter_{args.model}.jsonl"
    done = {r["d"] for r in load_jsonl(out_path)}
    todo = [r for r in queue if r["d"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"vol{args.volume}: queue={len(queue)} running={len(todo)} model={args.model}")

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run_item, args.volume, args.model, r, lines, registry): r
                   for r in todo}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                res = f.result()
            except Exception as exc:
                print(f"  [ERR] {exc}")
                continue
            with LOCK:
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    rows = load_jsonl(out_path)
    bad = [r for r in rows if not r["canonical"] and r["label"] not in {"AMBIGUOUS"}]
    print(f"done: {len(rows)} verdicts, unmapped={len(bad)}")


if __name__ == "__main__":
    main()
