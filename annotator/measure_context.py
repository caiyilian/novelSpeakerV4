"""Measure real token counts for whole-volume / half-volume prompts.

Chinese text is ~1 token per 1.5-2 characters; this script removes the guesswork
by asking the gateway for the authoritative `usage.prompt_tokens` of a few
padding-free payloads.  Cost: a handful of requests (tiny completion).

    python measure_context.py --volume 2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines, ROOT as D  # noqa: E402
from sens_client import chat  # noqa: E402

WORK = D / "work"


def numbered(lines: list[str], lo: int, hi: int) -> str:
    return "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, default=2)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    total_chars = sum(len(line) for line in lines)
    print(f"vol{vol}: {len(lines)} 行 / {total_chars} 字符")

    cases = {
        "全卷": (1, len(lines)),
        "半卷(前)": (1, len(lines) // 2),
        "四分之一": (1, len(lines) // 4),
        "10%": (1, max(1, len(lines) // 10)),
    }
    report = {}
    for name, (lo, hi) in cases.items():
        text = numbered(lines, lo, hi)
        payload = (
            "下面是小说原文片段。请只回复一个字：好。\n\n" + text
        )
        t0 = time.time()
        content, usage = chat(args.model,
                              [{"role": "user", "content": payload}],
                              max_tokens=8, temperature=0.0, timeout=1800,
                              tag=f"measure-{vol}-{name}")
        elapsed = round(time.time() - t0, 1)
        pt = usage.get("prompt_tokens")
        report[name] = {"lines": hi - lo + 1, "chars": len(text), "prompt_tokens": pt,
                        "elapsed_s": elapsed}
        print(f"  {name:<10} 行 {hi-lo+1:5d}  字符 {len(text):7d}  "
              f"实测 token {pt:>7}  ({elapsed}s)")

    # 解析比：token / 字符
    for name, info in report.items():
        if info["prompt_tokens"]:
            info["tokens_per_char"] = round(info["prompt_tokens"] / info["chars"], 4)
    out = WORK / f"measure_context_vol{vol}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写入 {out}")
    full = report.get("全卷", {}).get("prompt_tokens")
    if full:
        print(f"全卷 ≈ {full} token → "
              f"1M 上下文可放 {1048576/full:.1f} 卷，256K 可放 {262144/full:.1f} 卷")


if __name__ == "__main__":
    main()
