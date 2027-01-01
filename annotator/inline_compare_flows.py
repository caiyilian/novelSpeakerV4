"""内联方案的**干净对比**：用同一份初始标注（各方案预测），比较不同流程能否把它提升。

关键：答案 v2 是人工清洗过的（接近满分），拿它当 baseline 会让所有流程都"看起来
只能掉分"。要比较流程效果，必须用**有真实错误的起点**。

本脚本以 `annotator/results/baseline_volN_final/raw_output.txt`（方案7 的预测，
96.03%）为起点，跑：
  P1  直接 A（一步大窗口重标）
  P2  B+C（挑错 + 裁定）
  P3  A → B+C（完整三步，之前测过）

用法：python inline_compare_flows.py --flow bc --vols 4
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


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True, choices=["a", "bc", "abc"])
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--start-tag", default="final")
    ap.add_argument("--model-a", default="sensenova-6.9-flash")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.9-flash")
    args = ap.parse_args()

    out = WORK / "inline"
    tot_ok = tot_n = 0
    for vol in args.vols:
        gold = {r["d"]: r["final"] for r in load_jsonl(
            WORK / f"vol{vol}/final_decisions.jsonl")}
        reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))

        def score(labels):
            return sum(1 for d, g in gold.items()
                       if d in labels and (resolve_label(labels[d], reg) or labels[d])
                       == (resolve_label(g, reg) or g))

        # 起点：方案7 的预测（有真实错误）
        p = ANN / "results" / f"baseline_vol{vol}_{args.start_tag}" / "raw_output.txt"
        start = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
                except ValueError:
                    pass
        n = len(gold)
        print(f"\n=== vol{vol} flow={args.flow} | 起点 {score(start)}/{n} "
              f"({100*score(start)/n:.2f}%) ===", flush=True)

        cur = dict(start)
        if args.flow in ("a", "abc"):
            text = il.render(vol, cur)
            a_raw = irv.run(vol, text, args.model_a, irv.A_SYSTEM, irv.A_RULES,
                            f"vol{vol}-{args.flow}-A", 30000)
            cnt = 0
            for parts in parse_pipe_lines(a_raw, min_fields=2):
                if not parts[0].upper().startswith("D"):
                    continue
                try:
                    d = int(parts[0][1:])
                except ValueError:
                    continue
                if d in cur and parts[1].strip():
                    cur[d] = parts[1].strip()
                    cnt += 1
            print(f"  A 改动 {cnt} 条 → {score(cur)}/{n}", flush=True)

        if args.flow in ("bc", "abc"):
            acc, nb, nc = iex.run_bc(vol, cur, args.model_b, args.model_c,
                                     f"vol{vol}-{args.flow}")
            cur.update(acc)
            print(f"  B 质疑 {nb} / C 成立 {nc} / 采纳 {len(acc)} 条 "
                  f"→ {score(cur)}/{n}", flush=True)

        ok = score(cur)
        tot_ok += ok
        tot_n += n
        print(f"  → {ok}/{n} = {100*ok/n:.2f}%", flush=True)
        (out / f"vol{vol}_flow_{args.flow}.json").write_text(
            json.dumps({str(k): v for k, v in cur.items()}, ensure_ascii=False),
            encoding="utf-8")
    print(f"\n{'='*50}\nflow={args.flow} 合计 {tot_ok}/{tot_n} = "
          f"{100*tot_ok/max(tot_n,1):.2f}%")


if __name__ == "__main__":
    main()
