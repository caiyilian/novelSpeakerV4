"""P1 全量产物验收（用纪律 21 的方法）。

读 performance_directions_p1_full.json 的 results[vol] —— 每卷直接是一条一条的 dict。
剥掉位置词 + 机械词 + 填充词后，看剩余内容量。

验收标准：
  1. 去机械词后剩余内容量：中位 >=20 字，无 <8 字的条目
  2. 明确喻（像…/仿佛…）覆盖率 >=80%
  3. 本句判断词覆盖率 >=60%
  4. 规则通过（validation_problems 为空）
  5. truncation 0.0%
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics

SRC = pathlib.Path(
    "E:/projects/novel-voice-cast/backend/data/performance_directions_p1_full.json")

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
FILLER = ("随后", "然后", "接着", "之间", "处", "时", "的", "地", "得",
          "轻", "微", "略", "稍", "一点", "两", "半")

CJK = re.compile(r"[\u4e00-\u9fff]")
SIMILE = re.compile(r"像[^，。；]{2,24}|仿佛[^，。；]{2,24}")
JUDGE = ("显得", "带点", "有点", "透着", "显出", "似乎", "克制", "无奈",
         "惋惜", "揶揄", "自嘲", "郑重", "轻快", "沉重", "犹豫", "笃定",
         "迟疑", "不愿", "隐忍", "试探", "调侃", "不屑", "诚恳", "敷衍")


def residual(ctrl: str) -> str:
    s = ctrl
    for w in sorted(POSITION + MECHANICAL + FILLER, key=len, reverse=True):
        s = s.replace(w, "")
    return "".join(CJK.findall(s))


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    res = d["results"]

    rows = []
    for vol, v in res.items():
        if not isinstance(v, dict) or "performance_control" not in v:
            continue
        c = v.get("performance_control") or ""
        if not c:
            continue
        rows.append({
            "vol": vol,
            "d": v.get("dialogue_index"),
            "spk": v.get("speaker"),
            "text": v.get("text", ""),
            "ctrl": c,
            "res": residual(c),
            "problems": v.get("validation_problems") or [],
        })

    n = len(rows)
    if n == 0:
        print("没读到条目，检查 results 结构")
        return

    lens = [len(r["res"]) for r in rows]
    good = sum(1 for x in lens if x >= 8)
    simile = sum(1 for r in rows if SIMILE.search(r["ctrl"]))
    judge = sum(1 for r in rows if any(k in r["ctrl"] for k in JUDGE))
    clean = sum(1 for r in rows if not r["problems"])

    print(f"=== P1 全量验收 ===")
    print(f"条目 {n} 条（{len(res)} 卷）")
    print(f"调用 {d['llm_usage']['calls']} 次 / "
          f"prompt {d['llm_usage']['prompt_tokens']:,} / "
          f"completion {d['llm_usage']['completion_tokens']:,}")
    print(f"耗时 {d['elapsed_seconds']:.0f} 秒 / truncation {d['truncation_rate']}")
    print()
    print(f"{'验收项':<32s}{'实测':>12s}{'标准':>12s}{'判定':>6s}")
    print("-" * 64)

    def line(name, actual, target, ok):
        return f"{name:<32s}{actual:>12s}{target:>12s}{'✅' if ok else '❌':>6s}"

    med = statistics.median(lens)
    print(line("剩余内容量 中位", f"{med:.0f} 字", ">=20", med >= 20))
    print(line("剩余内容量 最小", f"{min(lens)} 字", ">=8", min(lens) >= 8))
    print(line("有具体内容占比", f"{100*good/n:.0f}%", "100%", good == n))
    print(line("明确喻覆盖", f"{100*simile/n:.0f}%", ">=80%", simile / n >= 0.8))
    print(line("本句判断覆盖", f"{100*judge/n:.0f}%", ">=60%", judge / n >= 0.6))
    print(line("规则无问题", f"{100*clean/n:.0f}%", ">=90%", clean / n >= 0.9))
    print(line("truncation", f"{d['truncation_rate']}", "0.0", d["truncation_rate"] == 0.0))
    print()

    print("=== 剩余内容最少的 5 条（人工复核重点）===")
    for r in sorted(rows, key=lambda x: len(x["res"]))[:5]:
        print(f"D{r['d']} [{r['spk']}] 剩 {len(r['res'])} 字")
        print(f"  原文: {r['text'][:45]}")
        print(f"  控制: {r['ctrl']}")
        print()

    print("=== 内容最丰富的 5 条 ===")
    for r in sorted(rows, key=lambda x: -len(x["res"]))[:5]:
        print(f"D{r['d']} [{r['spk']}] 剩 {len(r['res'])} 字")
        print(f"  原文: {r['text'][:45]}")
        print(f"  内容: {r['res']}")
        print()


if __name__ == "__main__":
    main()
