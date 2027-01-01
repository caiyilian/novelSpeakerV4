"""全卷排查"实体合并错误"：把两个不同的人折成同一个 canonical 的情况。

动机：vol4 的 registry 把「面包店老板」当成「里恩都」的 alias，
而原文 L3830 明写「揪住里恩都胸口如此大骂的是面包店老板」—— 两个不同的人。
这类错误会同时污染 gold 和评测（pred 用「面包店老板」被折成「里恩都」，正好等于错的 gold，
于是错误被掩盖成"正确"）。

排查思路（只报告，不改数据）：
1. 列出每卷所有 canonical 及其 aliases
2. 对每个 alias，找它是否在原文里与 canonical **同时出现于同一小窗口**
   （同一段里出现「A」和「B」，且 B 是 A 的 alias → 说明它们是两个不同实体）
3. 输出可疑清单供人工核验
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, read_lines, volume_dir  # noqa: E402

WORK = D / "work"


def main() -> None:
    print("排查：alias 与 canonical 在同一窗口同时出现（疑为两个不同实体）\n")
    for vol in range(1, 6):
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(
            encoding="utf-8"))
        lines = read_lines(volume_dir(vol) / "novel.txt")
        text = "\n".join(lines)

        suspects = []
        for c in reg.get("characters", []):
            can = c["canonical"]
            for a in (c.get("unique_aliases") or []):
                if a == can or len(a) < 2:
                    continue
                # 找同一行里 can 与 a 同时出现的行
                hits = []
                for i, ln in enumerate(lines, 1):
                    if can in ln and a in ln:
                        hits.append((i, ln.strip()[:80]))
                if hits:
                    suspects.append((can, a, hits[:2], len(hits)))

        if suspects:
            print(f"卷{vol}: 可疑 {len(suspects)} 处")
            for can, a, hits, n in suspects[:8]:
                print(f"  {can} ← {a}（同行共现 {n} 次）")
                for i, ln in hits:
                    print(f"      L{i}: {ln}")
        else:
            print(f"卷{vol}: 无")
        print()


if __name__ == "__main__":
    main()
