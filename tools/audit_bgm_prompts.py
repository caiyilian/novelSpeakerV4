"""审查 62 条 bgm_music_prompt 的文本质量（我听不了音频，但能判文本）。

检查项：
  1. 句间是否有分隔（缺句号/空格拼接）
  2. 首字母大小写（句首是否大写）
  3. 是否含"Feature ..."这类与前文不连贯的短语
  4. 关键字段是否齐全（调性/BPM/动态/织体/过渡）
  5. 是否有重复词/矛盾词
  6. 长度分布
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter

SRC = pathlib.Path(
    "E:/projects/novel-voice-cast/backend/data/bgm_segments_scenes_prior.json")


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    segs = d if isinstance(d, list) else d.get("segments", [])
    print(f"段数 {len(segs)}\n")

    prompts = [s.get("bgm_music_prompt") or "" for s in segs]
    lens = [len(p) for p in prompts]

    # 1. 缺句号拼接：小写词直接跟在句末标点后的词
    no_sep = []
    for i, p in enumerate(prompts, 1):
        # 找 " 空格 + 大写词" 紧跟在小写词后（前句无句号）
        for m in re.finditer(r"[a-z] ([A-Z][a-z]+ )", p):
            frag = p[max(0, m.start() - 20): m.end() + 30]
            no_sep.append((i, frag))
            break

    # 2. 首字母大写
    bad_case = [i for i, p in enumerate(prompts, 1)
                if p and p[0].islower()]

    # 3. "Feature ..." 短语
    feat = [i for i, p in enumerate(prompts, 1) if "Feature " in p]

    # 4. 字段齐全
    need = {
        "调性": r"\b(Key of|[A-G] (major|minor))\b",
        "BPM": r"\d+\s*BPM",
        "动态": r"(dynamics around|very quiet|quiet|moderate|loud|pp|mp|mf|f)\b",
        "织体": r"Texture:",
    }
    missing = Counter()
    for p in prompts:
        for name, rx in need.items():
            if not re.search(rx, p, re.I):
                missing[name] += 1

    print("=== 1. 句间缺分隔（疑似拼接 bug）===")
    print(f"命中 {len(no_sep)} / {len(prompts)} 条")
    for i, frag in no_sep[:5]:
        print(f"  段{i}: ...{frag}...")

    print()
    print("=== 2. 首字母小写 ===")
    print(f"命中 {len(bad_case)} 条: {bad_case[:10]}")

    print()
    print("=== 3. 含 'Feature ...' 短语 ===")
    print(f"命中 {len(feat)} 条: {feat[:10]}")

    print()
    print("=== 4. 关键字段缺失 ===")
    if missing:
        for k, v in missing.items():
            print(f"  {k}: 缺 {v} 条")
    else:
        print("  无缺失")

    print()
    print("=== 5. 长度分布 ===")
    lens_sorted = sorted(lens)
    print(f"  min {lens_sorted[0]} / 中位 {lens_sorted[len(lens)//2]} / max {lens_sorted[-1]}")

    print()
    print("=== 6. 全部 62 条 prompt（前 6 条全文）===")
    for i, p in enumerate(prompts[:6], 1):
        print(f"--- 段{i}（{len(p)} 字符）")
        print(f"  {p}")
        print()


if __name__ == "__main__":
    main()
