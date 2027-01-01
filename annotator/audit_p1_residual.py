"""P1 direction 抽检辅助：用"去机械词后剩余内容量"近似具体度。

前两次自动指标（v2 子串锚定率 / P1 anchor_specificity）都测错了对象。
本脚本换一个角度：把一条 control 里"任何句子都适用"的成分全部剥掉，看还剩什么。

剥掉三类：
  1. 位置词：句首/句尾/前半/后半/分句/末句…
  2. 机械词：语速/音量/气息/换气/尾音/重音/压低/放慢…
  3. 标点

剩下的才是"只可能对这一句说的话"。剩下 >=8 个汉字算有内容。
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path("E:/projects/novel-voice-cast/backend/data/_probe_P1_small.json")

POSITION = (
    "句首", "句尾", "句末", "句中", "前半", "后半", "第一", "第二", "第三",
    "最后", "分句", "开头", "结尾", "前一句", "后一句", "首字", "尾字",
    "四字", "二字", "三个字", "两个词", "这个词", "那句", "首句", "末句",
    "中段", "短句", "长句", "两句", "一句",
)
MECHANICAL = (
    "语速", "音量", "气息", "换气", "停顿", "尾音", "重音", "音调", "语调",
    "压低", "放慢", "加快", "略提", "略降", "略快", "略慢", "扬起", "下沉",
    "收住", "收束", "铺开", "推进", "平稳", "均衡", "匀速", "适中", "中低",
    "不抬高", "不拖", "拖长", "强调", "咬实", "轻落", "轻收", "平收",
    "加一点", "带一点", "略作", "稍作", "稍稍", "略微",
)
# 承接/填充词（也不构成内容）
FILLER = ("随后", "然后", "接着", "之间", "处", "时", "的", "地", "得",
          "轻", "微", "略", "稍", "一点", "两", "半")

CJK = re.compile(r"[\u4e00-\u9fff]")


def residual(ctrl: str) -> str:
    s = ctrl
    for w in sorted(POSITION + MECHANICAL + FILLER, key=len, reverse=True):
        s = s.replace(w, "")
    return "".join(CJK.findall(s))


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    results = data["results"]

    rows = []
    for k, v in results.items():
        c = v.get("performance_control") or ""
        if not c:
            continue
        r = residual(c)
        rows.append((k, len(r), r, c, v.get("text", "")))

    n = len(rows)
    good = [x for x in rows if x[1] >= 8]
    weak = [x for x in rows if x[1] < 8]
    print(f"P1_small 共 {n} 条")
    print(f"  去机械词后剩 >=8 汉字（有具体内容）: {len(good)} = {100*len(good)/n:.0f}%")
    print(f"  剩 <8 汉字（基本是纯机械描述）    : {len(weak)} = {100*len(weak)/n:.0f}%")
    print()
    lens = sorted(x[1] for x in rows)
    print(f"  剩余长度分布: min {lens[0]} / 中位 {lens[n//2]} / max {lens[-1]}")
    print()

    print("=== 内容最丰富的 6 条 ===")
    for k, l, r, c, t in sorted(good, key=lambda x: -x[1])[:6]:
        print(f"D{k}（剩 {l} 字）")
        print(f"  原文: {t[:50]}")
        print(f"  剩余: {r}")
        print(f"  全文: {c}")
        print()

    print("=== 最纯机械的 6 条（怀疑是泛话）===")
    for k, l, r, c, t in sorted(weak, key=lambda x: x[1])[:6]:
        print(f"D{k}（剩 {l} 字）")
        print(f"  原文: {t[:50]}")
        print(f"  全文: {c}")
        print()


if __name__ == "__main__":
    main()
