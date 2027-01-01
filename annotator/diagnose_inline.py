"""诊断：整卷内联方案的输出为什么是错的？

现象（卷2）：
  A 阶段改动 1280/1425 条，准确率从 100% 掉到 11.65%；
  输出里 D1|无人称引语|L1、D2|无人称引语|L2… 行号从 1 开始连续递增。

诊断结论：模型没有按"每条引语后的 <说话人>"去定位，而是**自己从第 1 行开始
数引语**，并且把行号当成了引语的序号。整卷 4000 行、1400+ 条引语，模型
无法可靠地把"第 N 条引语"和"原文的 D 编号"对齐——它在做**隐式计数**。

这不是提示词能修的：1400 条编号在 100K token 的上下文里，模型没有可对齐的锚点。

要让它对齐，必须给**显式锚点**：每条引语旁边直接写 D 编号，例如
    「这是最后一件了吧？」<D1|村民>
这样模型只需要"就地改写 <...> 里的内容"，不需要数数。

本脚本只打印诊断，不改任何东西。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
WORK = ROOT / "work"

vol = int(sys.argv[1]) if len(sys.argv) > 1 else 2
tag = sys.argv[2] if len(sys.argv) > 2 else "ir1"

a = (WORK / "inline" / f"vol{vol}_{tag}_A.txt").read_text(encoding="utf-8")
rows = []
for line in a.splitlines():
    p = [x.strip() for x in line.split("|")]
    if len(p) >= 3 and p[0].upper().startswith("D"):
        try:
            rows.append((int(p[0][1:]), p[1], p[2]))
        except ValueError:
            pass

print(f"vol{vol} A 输出 {len(rows)} 行")
nums = [r[0] for r in rows]
print(f"  D 编号范围 {min(nums)}..{max(nums)}，连续? "
      f"{'是' if nums == list(range(min(nums), max(nums) + 1)) else '否'}")
lines_cited = [r[2] for r in rows]
same_as_id = sum(1 for r in rows if r[2] == f"L{r[0]}")
print(f"  行号 == D 编号 的比例: {same_as_id}/{len(rows)} "
      f"({100*same_as_id/max(len(rows),1):.0f}%) ← 说明模型在把序号当行号")
labels = [r[1] for r in rows]
from collections import Counter
print(f"  标签分布: {Counter(labels).most_common(5)}")
print("\n结论：整卷内联但只写 <说话人> 时，模型无法把 D 编号对齐到原文，")
print("      必须把 D 编号也内联进文本（<D12|村民>），或改用分块（每块 30–50 条）。")
