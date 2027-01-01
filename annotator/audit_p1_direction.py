"""对 P1 direction 做人工抽检辅助：抽取 20 条，按三个问题给出可判证据。

三个问题（人工只需判"是/否"，机器负责把证据摆出来）：
  Q1 能套到别的句子上吗？（把 emphasis 和原句去掉，看剩下的部分是否只描述通用节奏）
  Q2 有"像…/仿佛…"这类明确喻吗？
  Q3 有本句特有的判断吗？（除位置词外，是否还有对这句话内容的判断）

本脚本只输出证据，不自动下结论 —— 因为前两次自动指标都错了。
"""
from __future__ import annotations

import json
import pathlib
import random
import re

SRC = pathlib.Path(
    "E:/projects/novel-voice-cast/backend/data/_probe_P1_small.json")

# 纯位置词（出现不算"具体内容"）
POSITION_WORDS = (
    "句首", "句尾", "句末", "句中", "前半", "后半", "第一", "第二", "最后",
    "分句", "开头", "结尾", "前一句", "后一句", "首字", "尾字", "四字", "二字",
    "三个字", "两个词", "这个词", "那句",
)
SIMILE_RE = re.compile(r"像[^，。]{2,20}|仿佛[^，。]{2,20}|似的")


def analyze(rec: dict) -> dict:
    text = rec.get("text", "")
    ctrl = rec.get("performance_control", "") or ""
    emph = [e for e in (rec.get("emphasis") or []) if e]

    # 位置词密度
    pos_hits = [w for w in POSITION_WORDS if w in ctrl]
    # 去掉位置词后剩下的字符数（粗算具体内容量）
    stripped = ctrl
    for w in POSITION_WORDS:
        stripped = stripped.replace(w, "")
    # 明确喻
    similes = SIMILE_RE.findall(ctrl)
    # 判断词（本句特有判断的线索）
    judgment = any(k in ctrl for k in
                   ("显得", "带点", "有点", "透着", "显出", "像是不", "似乎",
                    "克制", "无奈", "惋惜", "克制", "揶揄", "自嘲", "郑重",
                    "轻快", "沉重", "犹豫", "笃定", "迟疑"))

    return {
        "n_pos": len(pos_hits),
        "pos": pos_hits[:4],
        "rest_len": len(stripped),
        "similes": similes[:2],
        "judgment": judgment,
        "ctrl_len": len(ctrl),
    }


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    results = data["results"]
    keys = list(results)
    random.seed(20270101)
    sample = random.sample(keys, min(20, len(keys)))

    print(f"P1_small 共 {len(keys)} 条，随机抽 {len(sample)} 条\n")
    print("Q1=能套用吗  Q2=有明确喻  Q3=有本句判断")
    print("（Q1 由人工判，机器给位置词密度与去位置词后剩余长度）\n")

    stats = {"pos_mean": 0, "simile": 0, "judgment": 0}
    for i, k in enumerate(sample, 1):
        r = results[k]
        a = analyze(r)
        stats["pos_mean"] += a["n_pos"]
        if a["similes"]:
            stats["simile"] += 1
        if a["judgment"]:
            stats["judgment"] += 1
        print(f"[{i:2d}] D{k} {r.get('speaker','')}")
        print(f"     原文: {r.get('text','')[:60]}")
        print(f"     控制: {a['ctrl_len']}字 | 位置词 {a['n_pos']}个{a['pos']} "
              f"| 去位置词后剩 {a['rest_len']} 字")
        print(f"     Q2明确喻: {a['similes'] or '无'}")
        print(f"     Q3本句判断: {'有' if a['judgment'] else '无'}")
        print()

    n = len(sample)
    print(f"=== 抽检统计（n={n}）===")
    print(f"  位置词均值 {stats['pos_mean']/n:.1f} 个/条")
    print(f"  Q2 有明确喻 {stats['simile']}/{n} = {100*stats['simile']/n:.0f}%")
    print(f"  Q3 有本句判断 {stats['judgment']}/{n} = {100*stats['judgment']/n:.0f}%")


if __name__ == "__main__":
    main()
