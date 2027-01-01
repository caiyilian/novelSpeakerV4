"""与国际文献口径对齐的评测：只在「人物归属」子集上算，剥离无人称与非人物。

动机
----
国际说话人归属文献（SPC / CSI / PDNC）评的是「引语 → 说话人实体」，
不把"无人称引语"当成一个合法答案类别。我们的主指标把 7009 条全算进去，
其中 131 条（1.9%）是无人称。要跟文献数字对比，必须把这一部分剥掉。

两种剥离方式：
  A. 剔除分母（denominator-excluded）—— 只算人物归属子集的正确率
  B. 保留分母但把无人称算对（denominator-included）—— 即现有主指标

本脚本同时给出，以判断"我们的 96.89% 到底还剩多少空间"。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402
sys.path.insert(0, str(ANN))
from eval_cli import load_pred  # noqa: E402

WORK = D / "work"
NON_PERSON = "无人称引语"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-pattern",
                    default="annotator/results/baseline_vol{v}_final/raw_output.txt")
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    print(f"{'卷':>4s} {'全量':>8s} {'人物子集':>9s} {'无人称':>7s} "
          f"{'全量正确':>9s} {'子集正确':>9s} {'差额':>7s}")
    tot_all = tot_person = tot_np = ok_all = ok_person = 0
    for vol in args.vols:
        gold = {}
        for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[int(r["d"])] = r["final"]
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

        def cm(x: str) -> str:
            return resolve_label(x, reg) or x

        pred = load_pred(pathlib.Path(args.pred_pattern.format(v=vol)))

        n_all = len(gold)
        n_person = sum(1 for g in gold.values() if g != NON_PERSON)
        n_np = n_all - n_person
        o_all = sum(1 for d, g in gold.items()
                    if d in pred and pred[d] and cm(pred[d]) == cm(g))
        o_person = sum(1 for d, g in gold.items()
                       if g != NON_PERSON and d in pred and pred[d]
                       and cm(pred[d]) == cm(g))

        tot_all += n_all
        tot_person += n_person
        tot_np += n_np
        ok_all += o_all
        ok_person += o_person

        p_all = 100 * o_all / n_all
        p_per = 100 * o_person / n_person
        print(f"{vol:>4d} {n_all:>8d} {n_person:>9d} {n_np:>7d} "
              f"{p_all:>8.2f}% {p_per:>8.2f}% {p_per-p_all:>+6.2f}pp")

    p_all = 100 * ok_all / tot_all
    p_per = 100 * ok_person / tot_person
    print(f"{'加权':>4s} {tot_all:>8d} {tot_person:>9d} {tot_np:>7d} "
          f"{p_all:>8.2f}% {p_per:>8.2f}% {p_per-p_all:>+6.2f}pp")
    print()
    print(f"无人称占比 {100*tot_np/tot_all:.2f}%（{tot_np}/{tot_all}）")
    print(f"文献可比口径（人物子集）：{p_per:.2f}%")
    print(f"剩余可错条数：{tot_person - ok_person} 条 / {tot_person} 条")


if __name__ == "__main__":
    main()
