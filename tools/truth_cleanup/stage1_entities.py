"""Stage 1: build a per-volume entity registry from the full novel text."""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompts
from dataset import ROOT, build_records, label_vocabulary, read_lines
from sens_client import chat, extract_json

WORK = ROOT / "work"


def _numbered(lines: list[str]) -> str:
    return "\n".join(f"L{i}: {line}" for i, line in enumerate(lines, 1))


def run_one(volume: int, model: str, lines: list[str], vocab: dict[str, int]) -> dict:
    messages = prompts.entity_messages(_numbered(lines), vocab)
    started = time.time()
    budget = 30000
    for _ in range(3):
        text, usage = chat(
            model, messages,
            max_tokens=budget, temperature=0.0, timeout=1800,
            tag=f"vol{volume}-entities-{model}",
        )
        if usage.get("_finish_reason") != "length":
            break
        budget *= 2
    out_dir = WORK / f"vol{volume}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"entities_raw_{model}.txt").write_text(text, encoding="utf-8")
    try:
        data = extract_json(text)
    except Exception as exc:
        raise SystemExit(f"vol{volume} {model}: JSON parse failed: {exc}\n{text[:400]}")
    data.setdefault("characters", [])
    data["_meta"] = {"model": model, "elapsed": round(time.time() - started, 1),
                     "usage": usage, "prompt_version": prompts.PROMPT_VERSION}
    (out_dir / f"entities_{model}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return data


def _count(text: str, needle: str) -> int:
    return text.count(needle)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["sensenova-6.9-flash", "deepseek-flash"])
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / "data" / f"volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    vocab = label_vocabulary(build_records(args.volume))
    novel = "\n".join(lines)

    with ThreadPoolExecutor(max_workers=len(args.models)) as pool:
        futures = {m: pool.submit(run_one, args.volume, m, lines, vocab) for m in args.models}
        results = {}
        for m, f in futures.items():
            try:
                results[m] = f.result()
            except SystemExit as exc:
                print(f"[FAIL] {m}: {exc}")

    for m, data in results.items():
        chars = data["characters"]
        print(f"\n== {m}: {len(chars)} entities, {data['_meta']['elapsed']}s ==")
        for c in chars:
            can = c.get("canonical", "")
            n = _count(novel, can)
            aliases = c.get("unique_aliases", [])
            print(f"  {c.get('id','?'):>4} {can:<12} x{n:<4} aliases={aliases[:5]}")


if __name__ == "__main__":
    main()
