"""给 A′ 加"强制对答检查"提示词，再测置信度判别力。

上一版（conf1）：
  低置信 98 条、精确率 15.3%、召回 20.5% —— 等于随机。
问题：模型对"整卷通读后的直觉"打置信度，没有锚点。

这一版改为**逐条强制自问三个问题**（内联进每条旁边）：
  a) 引语前 2 行有没有「XX 说/问/答」直接点名？
  b) 前一句是不是同一个人的话？（若是，本轮可能错）
  c) 引号内容是不是拟声/被谈论的词/没说出口的话？
只要有任意一条"否/是"的异常，就标低置信。

用法：python inline_confidence2.py --volume 4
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
import inline_confidence as ic  # noqa: E402

WORK = D / "work"

SYSTEM = "你是小说对话标注的校对员。你会拿到整卷小说，每句引语后面标着 <D编号|说话人>。"

RULES = """
【任务】下面是一整卷小说，每句「」引语后面跟着 `<D编号|说话人>`。
请**逐条**做三项检查，把检查不通过的列出来。

对每一条引语，在心里按顺序问：
  Q1【点名检查】这句引语前后两行内，有没有出现「<当前说话人> + 说/问/答/道/喊/喃」
     这样直接点名的写法？
  Q2【轮次检查】紧挨着的**前一句**引语，说话人是不是同一个人？
     如果前后两句是同一个人，按对话常识要怀疑（除非原文明写同一人连说）。
  Q3【非台词检查】引号内是不是：拟声词 / 被讨论的词句（原文有「这句」「这个称呼」「所谓」）/
     角色没说出口的话（原文有「没有说」「还来不及说」「心想」）？
     如果是，当前说话人应该改成 `无人称引语`。

【输出】
- Q3 命中 → `D编号|改|无人称引语|理由`
- Q1 无点名 且 Q2 同人 → `D编号|疑|理由`
- Q1 有明确点名且与当前标注的说话人**不一致** → `D编号|改|新说话人|理由`
- 其余不用输出。

只输出上述几类，不要输出检查通过的条目，不要表头、不要解释。
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--tag", default="conf2")
    ap.add_argument("--max-out", type=int, default=30000)
    args = ap.parse_args()

    vol = args.volume
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass

    text = ic.render_with_conf(vol, start, {})
    t0 = time.time()
    content, usage = chat(args.model,
                          [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{text}\n\n{RULES}"}],
                          max_tokens=args.max_out, temperature=0.0, timeout=3600,
                          tag=f"vol{vol}-{args.tag}")
    print(f"  {args.tag} {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')} "
          f"completion={usage.get('completion_tokens')}", flush=True)
    (WORK / "inline" / f"vol{vol}_{args.tag}.txt").write_text(content, encoding="utf-8")

    fixes, doubts = {}, {}
    for parts in parse_pipe_lines(content, min_fields=3):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        if parts[1] == "改":
            fixes[d] = parts[2].strip()
        elif parts[1] == "疑":
            doubts[d] = parts[2].strip() if len(parts) > 2 else ""

    def cm(x):
        return resolve_label(x, reg) or x

    def score(labels):
        return sum(1 for d, g in gold.items()
                   if d in labels and cm(labels[d]) == cm(g))

    n = len(gold)
    wrong = {d for d in gold if cm(start.get(d, "")) != cm(gold[d])}
    print(f"起点 {score(start)}/{n} = {100*score(start)/n:.2f}%")
    print(f"改动建议 {len(fixes)} 条（其中命中真错误 "
          f"{len(set(fixes) & wrong)}），疑点 {len(doubts)} 条"
          f"（命中 {len(set(doubts) & wrong)}）")

    final = dict(start)
    final.update({d: lab for d, lab in fixes.items() if len(lab) <= 12})
    ok = score(final)
    print(f"采纳改动后 {ok}/{n} = {100*ok/n:.2f}%")
    out = {"fixes": {str(k): v for k, v in fixes.items()},
           "doubts": {str(k): v for k, v in doubts.items()}}
    (WORK / "inline" / f"vol{vol}_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
