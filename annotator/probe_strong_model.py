"""用未试过的强模型（glm-5.3）做从零标注，对比现有 6.9-flash。

动机：突破现有上限的三条路之一是"换更强模型"，而模型池里有 glm-5.3 从未试过。
判定：若 glm-5.3 的从零标注 > 起点，说明"用强模型整体重标"是可提准路径
      （现行所有"修订"方案都受"起点太高"限制，见 docs/reviews/项目状态总览）。

用法：python annotator/probe_strong_model.py --vol 4 --model glm-5.3
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ANN))
sys.path.insert(0, str(ROOT / "tools"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402
from novellib import llm  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_pure_abc as pabc  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--model", default="glm-5.3")
    ap.add_argument("--tag", default="glm53")
    ap.add_argument("--max-out", type=int, default=13000)
    args = ap.parse_args()

    vol = args.vol
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines())}
    n = len(gold)

    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    def score(lab: dict[int, str]) -> int:
        return sum(1 for d, g in gold.items()
                   if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" /
                 "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass

    text0 = il.render(vol, {}, missing="???")
    payload = f"{text0}\n\n{pabc.A_EMPTY_RULES}"

    print(f"卷{vol}：{n} 条，起点 {100*score(start)/n:.2f}%")
    print(f"模型 {args.model}，max_tokens={args.max_out}")
    try:
        content, usage = llm.call(
            args.model,
            [{"role": "system", "content": "你是小说对话标注员，按给定格式输出。"},
             {"role": "user", "content": payload}],
            max_tokens=args.max_out, temperature=0.0, timeout=3600,
            tag=f"vol{vol}-{args.tag}-pureA",
            task_key=f"strongA:v{vol}:{args.model}:{args.max_out}",
            self_check=llm.check_not_empty())
    except Exception as exc:  # noqa: BLE001
        print(f"失败：{type(exc).__name__}: {str(exc)[:200]}")
        return

    (OUT / f"vol{vol}_{args.tag}_pureA.txt").write_text(content, encoding="utf-8")
    labels = {}
    for parts in llm.parse_pipe_lines(content, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            labels[int(parts[0][1:])] = parts[1].strip()
        except ValueError:
            continue

    cov = len([d for d in labels if d in gold])
    ok = score(labels)
    print(f"  输出 {len(labels)} 条，覆盖 {cov}/{n} = {100*cov/n:.1f}%")
    print(f"  prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
          f"finish={usage.get('_finish_reason')} {usage.get('_elapsed')}s")
    print(f"  从零标注 {ok}/{n} = {100*ok/n:.2f}%  "
          f"（对比：起点 {100*score(start)/n:.2f}%，6.9-flash 纯A 93.27%）")
    (OUT / f"vol{vol}_{args.tag}_pureA.json").write_text(
        json.dumps({str(k): v for k, v in labels.items()}, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
