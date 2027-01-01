"""内联方案的 A′ 阶段：让 A 不只输出"改动"，而是对**每一条**给出置信度。

动机（docs/内联方案变体实验_2027-01-01.md）：
  A 只改 55 条、其中仅 9 条命中真错误（16%），召回率是整条链路的瓶颈。
  如果让 A 对全部 1400+ 条打置信度，就能把"它没把握的部分"也交出去，
  而不是只依赖它主动改。

输出格式约定：
    <D12|罗伦斯|3>    ← 3 = 置信度低
这样置信度直接内联在文本里，B 阶段能看到"哪里 A 自己也不确定"，
定位质疑目标时就有依据，不必靠它自己找。

用法：
  python inline_confidence.py --volume 4 --model sensenova-6.9-flash
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = D / "work"
QRE = re.compile(r"「([^」]{0,400})」")

SYSTEM = ("你是小说对话标注员。你会拿到整卷小说，每句引语后面写着 "
          "<D编号|说话人>。请为每一条给出你对这个判断的把握程度。")

RULES = """
【任务】下面是整卷小说。每句「」引语后面都跟着 `<D编号|说话人>`。

请通读全文，然后**为每一条**评估"当前说话人判断有多可靠"，分三档：

  3 = 很确定（原文紧邻处有明确的「某某说道」「某某回答」等确凿依据）
  2 = 大致确定（依据是对话轮次、上下文推论，没有直接点名）
  1 = 很没把握（看不出是谁、或有两个以上都可能）

【重要】
- 你**不需要**改说话人，只需要给把握程度。（若同时想改，也可以改，格式见下）
- 判断依据要真的来自原文，不要凭"这个名字看起来像"。

【输出格式】只输出**置信度不高的**条目（1 和 2），每行：
D编号|置信度|理由（不超过20字）
不要输出置信度 3 的条目——那部分视为无需复核。
"""

REVISED = """
【附加】如果你认为某条的说话人明确错了，可以这样写（可同时给置信度）：
D编号|改|新说话人|理由（不超过20字）
"""


def render_with_conf(vol: int, labels: dict[int, str], conf: dict[int, int]) -> str:
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    by_line: dict[int, list[int]] = {}
    for r in recs:
        by_line.setdefault(r["line"], []).append(r["d"])
    out = []
    for ln, text in enumerate(lines, 1):
        ids = by_line.get(ln, [])
        if ids:
            it = iter(ids)

            def repl(m, it=it):
                d = next(it, None)
                if d is None:
                    return m.group(0)
                lab = labels.get(d, "???")
                c = conf.get(d)
                return f"{m.group(0)}<D{d}|{lab}{'|' + str(c) if c else ''}>"

            text = QRE.sub(repl, text)
        out.append(text)
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--tag", default="conf1")
    ap.add_argument("--start-tag", default="final")
    ap.add_argument("--max-out", type=int, default=30000)
    args = ap.parse_args()

    vol = args.volume
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_{args.start_tag}" /
                 "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass

    text = render_with_conf(vol, start, {})
    t0 = time.time()
    content, usage = chat(args.model,
                          [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": f"{text}\n\n{RULES}\n{REVISED}"}],
                          max_tokens=args.max_out, temperature=0.0, timeout=3600,
                          tag=f"vol{vol}-{args.tag}-A")
    print(f"  A′ {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')} "
          f"completion={usage.get('completion_tokens')} "
          f"finish={usage.get('_finish_reason')}", flush=True)
    (WORK / "inline" / f"vol{vol}_{args.tag}_A.txt").write_text(content, encoding="utf-8")

    low, revised = {}, {}
    for parts in parse_pipe_lines(content, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        if parts[1] == "改" and len(parts) >= 3:
            revised[d] = parts[2].strip()
        else:
            try:
                low[d] = int(parts[1])
            except ValueError:
                continue

    def canon(x):
        return resolve_label(x, reg) or x

    def score(labels):
        return sum(1 for d, g in gold.items()
                   if d in labels and canon(labels[d]) == canon(g))

    n = len(gold)
    print(f"起点 {score(start)}/{n} = {100*score(start)/n:.2f}%")
    print(f"低置信 {len(low)} 条，主动改动 {len(revised)} 条")

    # 关键指标：低置信条目里，有多少是真的错了？
    wrong = [d for d in gold if canon(start.get(d, "")) != canon(gold[d])]
    low_hit = [d for d in wrong if d in low]
    print(f"起点错误 {len(wrong)} 条，被标为低置信的 {len(low_hit)} 条 "
          f"(命中率 {100*len(low_hit)/max(len(wrong),1):.1f}%)")
    print(f"低置信总数 {len(low)}，精确率 {100*len(low_hit)/max(len(low),1):.1f}%")

    out = {"low": {str(k): v for k, v in low.items()},
           "revised": {str(k): v for k, v in revised.items()}}
    (WORK / "inline" / f"vol{vol}_{args.tag}_A.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
