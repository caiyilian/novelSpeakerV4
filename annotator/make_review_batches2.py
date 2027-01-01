"""为剩余"疑似答案错误"生成子代理批次（增强版提示词）。

与上一轮的区别：
  * 要求每条**同时给出排除理由**（为什么不是另一个候选），而不只是结论；
  * 明确列出本项目已知的三类"多数派盲区"，并示范正确的排除写法；
  * 批次更小（5–6 条），让评审者有时间逐条推敲。

输出：work/review_batches2/volN_bK.md
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"


def main() -> None:
    rest = json.loads((WORK / "_rest_suspects.json").read_text(encoding="utf-8"))
    out_dir = WORK / "review_batches2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    made = []
    by_vol: dict[int, list] = {}
    for r in rest:
        by_vol.setdefault(r["vol"], []).append(r)
    for vol, items in sorted(by_vol.items()):
        if vol not in cache:
            lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
            recs = {r["d"]: r for r in build_records(vol)}
            cache[vol] = (lines, recs)
        lines, recs = cache[vol]
        per = 6
        for k in range(0, len(items), per):
            chunk = items[k:k + per]
            parts = [
                f"# 第 {vol} 卷 · 答案复核（第 {k//per+1} 批，{len(chunk)} 条）",
                "",
                "下面是原文片段、当前**参考答案**，以及一批标注者的**不同结论**。",
                "请判断：**参考答案是否标错？**",
                "",
                "## 判定前必须先排除的三个陷阱",
                "这三类是本项目实测中「所有人都判错」的高发区：",
                "",
                "**陷阱 1：引号被当作语言材料谈论**",
                "原文出现「这句话」「这两个字」「这个称呼」「所谓」「名为」「形容」「意思是」等，",
                "引号内容只是被讨论的词，**不是当场说出的话** → `无人称引语`。",
                "反例：若只是「一副『X』的表情」「仿佛在说『X』」且主体明确，则归该主体。",
                "",
                "**陷阱 2：纯拟声**",
                "引号内只有声音字（「咚」「啪唰」「叩、叩」「呼噜」）→ `无人称引语`。",
                "",
                "**陷阱 3：未出口的话**",
                "原文写「没有说」「还来不及说」「不确定他打不打算说」「心里想着『X』」→ `无人称引语`",
                "（但纯内心独白且明确归属某人的，归该人）。",
                "",
                "## 输出格式（每条两行，缺一不可）",
                "```",
                "D编号|答案错|正确标签|L行号|采纳理由（引用决定性原文片段，≤40字）",
                "    排除|为什么不是「<另一候选>」：<引用原文片段，≤30字>",
                "```",
                "若答案正确：",
                "```",
                "D编号|答案对|L行号|依据（说明为什么现有答案成立）",
                "    排除|为什么不是「<标注者给的标签>」：<引用原文，≤30字>",
                "```",
                "",
                "---",
            ]
            for v in chunk:
                d, r = v["d"], recs[v["d"]]
                ln = r["line"]
                parts.append(f"\n## D{d}（第 {ln} 行）\n")
                parts.append(f"- 引语：{r['quote']}")
                parts.append(f"- 参考答案：`{v['answer']}`")
                parts.append(f"- 标注者结论：`{v['consensus']}`（{v['n']}/{v['total']}）")
                parts.append("")
                for kk in range(max(1, ln - 12), min(len(lines), ln + 12) + 1):
                    mark = "**>>**" if kk == ln else ""
                    parts.append(f"    {mark} L{kk}: {lines[kk-1]}")
            path = out_dir / f"vol{vol}_b{k//per+1}.md"
            path.write_text("\n".join(parts) + "\n", encoding="utf-8")
            made.append((vol, k // per + 1, len(chunk)))
    for vol, k, n in made:
        print(f"  vol{vol}_b{k}.md: {n} 条")


if __name__ == "__main__":
    main()
