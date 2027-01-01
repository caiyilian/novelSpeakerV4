"""纯 ABC 方案：从**零标注**开始跑 A→B→C。

之前所有 ABC 实验都是从"已有标注"（答案 v2 或方案7 预测）出发，那是"修订"。
本脚本不提供任何初始标注（内联成 `???`），检验 A 能否从零标出全卷。

对比口径（同一答案 v2）：
  baseline-0   零标注直接打分（应为 0%）
  A            A 从零标完
  A→B→C       A 标完后交 B 挑错、C 裁定

用法：python inline_pure_abc.py --volume 4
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
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_review as irv  # noqa: E402
import inline_experiment as iex  # noqa: E402

WORK = D / "work"

# 从零标注：要求 A 输出**全部**条目，而不是只输出改动
A_EMPTY_RULES = """
【任务】下面是整卷小说。每句「」引语后面都跟着 `<D编号|???>`，表示这句还没有标注。

请**为每一条**判定说话人，并把 `???` 替换成你的判断。

【判定规则】
1. 依据上下文：引语紧邻处谁说了话、谁做了动作、谁在回应谁。
2. 若这句不是任何人当场说出的台词（纯环境声/物体声/拟声词、被当作语言材料谈论的词句、
   单独被强调的字词、角色**明确**没说出的话），标 `无人称引语`。
3. **反例——以下不要判无人称**：「一副『X』的表情」「仿佛在说『X』的眼神」「喊着『X』」
   这类神态/姿态字幕或当场发言，要归给对应主体。
   **最硬的一条**：只要原文出现了「X 说 / 道 / 问 / 回答 / 嘀咕 / 喃喃 / 心想 / 喊 / 叫」，
   必须归给 X，不得判无人称。
4. 人物身份的揭示可能在很远的前后文，请通读全卷。
5. 同一角色全卷统一称呼：有名字用名字（本名优先），没名字用职业。

【输出格式】每条一行，必须覆盖全部条目：
D编号|说话人
不要表头、不要解释。
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="pureabc")
    ap.add_argument("--model-a", default="sensenova-6.9-flash")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.9-flash")
    ap.add_argument("--skip-b", action="store_true", help="只测 A 从零标注")
    args = ap.parse_args()

    vol = args.volume
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    n = len(gold)

    def cm(x):
        return resolve_label(x, reg) or x

    def score(labels):
        return sum(1 for d, g in gold.items()
                   if d in labels and labels.get(d) and cm(labels[d]) == cm(g))

    # 零标注内联
    text0 = il.render(vol, {}, missing="???")
    t0 = time.time()
    a_raw, usage = chat(args.model_a,
                        [{"role": "system", "content": irv.A_SYSTEM},
                         {"role": "user", "content": f"{text0}\n\n{A_EMPTY_RULES}"}],
                        max_tokens=40000, temperature=0.0, timeout=3600,
                        tag=f"vol{vol}-{args.tag}-A")
    a_labels = {}
    for parts in parse_pipe_lines(a_raw, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            a_labels[int(parts[0][1:])] = parts[1].strip()
        except ValueError:
            continue
    out = WORK / "inline"
    (out / f"vol{vol}_{args.tag}_A.txt").write_text(a_raw, encoding="utf-8")
    (out / f"vol{vol}_{args.tag}_A.json").write_text(
        json.dumps({str(k): v for k, v in a_labels.items()}, ensure_ascii=False),
        encoding="utf-8")
    print(f"vol{vol} 纯A：输出 {len(a_labels)}/{n} 条，"
          f"{score(a_labels)}/{n} = {100*score(a_labels)/n:.2f}% "
          f"({round(time.time()-t0,0)}s, prompt={usage.get('prompt_tokens')})", flush=True)

    if args.skip_b:
        return
    acc, nb, nc = iex.run_bc(vol, a_labels, args.model_b, args.model_c, f"vol{vol}-{args.tag}")
    final = dict(a_labels)
    final.update(acc)
    print(f"  纯ABC：B 质疑 {nb}，C 成立 {nc}，采纳 {len(acc)} → "
          f"{score(final)}/{n} = {100*score(final)/n:.2f}%", flush=True)
    (out / f"vol{vol}_{args.tag}_ABC.json").write_text(
        json.dumps({str(k): v for k, v in final.items()}, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
