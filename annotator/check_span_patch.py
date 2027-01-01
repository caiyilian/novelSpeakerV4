"""核查 correct_v2 的"跨段配对"修复：把几千字整段包进一对「」的规模与危害。

动机（从 checkpoint 里发现）
--------------------------
`.checkpoint/第1卷/corrections.jsonl` 里一条 wrong_symbol 修复：

    start_offset: 131052, end_offset: 134723   ← 跨 3671 个字符
    original:   [这些是我们也没预料到的事……「咱可不想被人讨债讨到北方来。]
    replacement:「这些是我们也没预料到的事……「咱可不想被人讨债讨到北方来。」
    verifier_reason: "规则标准化选择候选，检测错误数 353 -> 353"   ← 没改善
    status: "fixed"                                              ← 却记为已修

即：把开头 `[` 与结尾 `]` 配成一对，中间 3671 字的整段（含大量内部「」）
全被包进外层「」。这与 sota 报的"改名开销"、correct-v2 报的"多包"是同一现象。

本脚本量化：
1. 有多少条 fix 跨度过大（>200 字符）
2. 它们的 verifier_reason 是否显示"无改善"
3. 这类修复对括号计数的净影响
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter

CKPT = pathlib.Path("E:/projects/novel_correct_v2/.checkpoint/第1卷/corrections.jsonl")
SPAN_LIMIT = 200          # 超过这个跨度视为"跨段配对"，正常单符号替换应 <10


def main() -> None:
    recs = []
    for line in CKPT.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    print(f"读入 {len(recs)} 条修正记录\n")

    big = []
    for r in recs:
        fd = r.get("fix_detail") or {}
        s, e = fd.get("start_offset"), fd.get("end_offset")
        if s is None or e is None:
            continue
        span = abs(int(e) - int(s))
        if span > SPAN_LIMIT:
            big.append((span, r))

    print(f"跨度 > {SPAN_LIMIT} 字符的修复：{len(big)} 条 "
          f"（占 {100*len(big)/max(len(recs),1):.1f}%）")
    if big:
        spans = sorted(b[0] for b in big)
        print(f"  跨度分布：min {spans[0]} / 中位 {spans[len(spans)//2]} / max {spans[-1]}")
        print()
        print("  明细（前 6 条）：")
        for span, r in big[:6]:
            fd = r["fix_detail"]
            print(f"    跨度 {span:5d}  L{r.get('line_number')}  "
                  f"status={r.get('status')}  "
                  f"verifier={r.get('verifier_reason', '')[:50]}")
            print(f"      original_text={r.get('original_text')!r} "
                  f"fix={str(r.get('fix_applied'))[:30]!r}")

    # 检查"无改善却记为 fixed"
    print()
    no_gain_fixed = [
        r for r in recs
        if r.get("status") == "fixed"
        and "->" in (r.get("verifier_reason") or "")
        and len(set(
            (r["verifier_reason"].split("检测错误数")[-1]).split("->"))) <= 1
    ]
    print(f"'错误数无变化却记为 fixed'：{len(no_gain_fixed)} 条")
    for r in no_gain_fixed[:4]:
        print(f"  L{r.get('line_number')} {r.get('verifier_reason','')[:60]}")

    # 跨度与 status 的相关性
    print()
    print("跨度区间 vs status：")
    buckets: Counter = Counter()
    for r in recs:
        fd = r.get("fix_detail") or {}
        s, e = fd.get("start_offset"), fd.get("end_offset")
        if s is None or e is None:
            continue
        span = abs(int(e) - int(s))
        k = "0-10" if span <= 10 else "11-100" if span <= 100 else \
            "101-500" if span <= 500 else "500+"
        buckets[(k, r.get("status"))] += 1
    for k in ("0-10", "11-100", "101-500", "500+"):
        row = {s: c for (kk, s), c in buckets.items() if kk == k}
        if row:
            print(f"  {k:8s} {row}")


if __name__ == "__main__":
    main()
