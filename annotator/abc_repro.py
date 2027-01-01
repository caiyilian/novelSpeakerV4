"""修订版 ABC 的可复现性检验：重跑一遍，看是否还能得到 ~98.5%。

流程（与 98.50% 完全一致）：
  起点 = 方案7 预测（annotator/results/baseline_volN_final/raw_output.txt）
  A   = 6.9-flash 整卷内联修正（只输出改动）
  B   = deepseek-flash 整卷挑错
  C   = 6.9-flash 裁定（成立 + 与 B 一致才采纳）

用法：python abc_repro.py --vols 1 2 3 4 5 --tag repro1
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--tag", default="repro1")
    ap.add_argument("--model-a", default="sensenova-6.9-flash")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.9-flash")
    args = ap.parse_args()

    out = WORK / "inline"
    rows = []
    for vol in args.vols:
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}

        def cm(x):
            return resolve_label(x, reg) or x

        def score(labels):
            return sum(1 for d, g in gold.items()
                       if d in labels and labels[d] and cm(labels[d]) == cm(g))

        start = {}
        p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
        for line in p.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
                except ValueError:
                    pass
        n = len(gold)
        t0 = time.time()

        # A
        text = il.render(vol, start)
        a_raw, usage_a = chat(args.model_a,
                              [{"role": "system", "content": irv.A_SYSTEM},
                               {"role": "user", "content": f"{text}\n\n{irv.A_RULES}"}],
                              max_tokens=30000, temperature=0.0, timeout=3600,
                              tag=f"vol{vol}-{args.tag}-A")
        (out / f"vol{vol}_{args.tag}_A.txt").write_text(a_raw, encoding="utf-8")
        after_a = dict(start)
        n_a = 0
        for parts in parse_pipe_lines(a_raw, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            try:
                d = int(parts[0][1:])
            except ValueError:
                continue
            if d in after_a and parts[1].strip():
                after_a[d] = parts[1].strip()
                n_a += 1

        # --- 自检：A 输出规模必须与"改动条目数"对得上 ---
        # 历史事故：vol2_ir2_A.json 与答案 1425 条逐条相同，但 A 的原始输出只有 70 行/3.7KB。
        # A 的提示词只输出改动条目，n 条改动必须来自 ≥n 行输出。这里做硬校验。
        a_lines = sum(1 for parts in parse_pipe_lines(a_raw, min_fields=2)
                      if parts[0].upper().startswith("D"))
        if n_a > a_lines:
            raise SystemExit(f"vol{vol}: A 改动 {n_a} 条 > 输出行数 {a_lines}，产物不可信，中止")
        n_dup_gold = sum(1 for d in after_a
                         if d in start and after_a[d] != start[d]
                         and after_a[d] == gold.get(d))
        n_chg = sum(1 for d in after_a if d in start and after_a[d] != start[d])
        if n_chg and n_dup_gold / n_chg > 0.9 and n_chg >= 20:
            raise SystemExit(f"vol{vol}: A 改动 {n_chg} 条里 {n_dup_gold} 条与答案一致"
                             f"（{100*n_dup_gold/n_chg:.0f}%），疑似评测污染，中止")
        print(f"  自检 OK：A 输出 {a_lines} 行，改动 {n_chg} 条（与答案一致 {n_dup_gold} 条）",
              flush=True)

        # B + C
        acc, nb, nc = iex.run_bc(vol, after_a, args.model_b, args.model_c,
                                 f"vol{vol}-{args.tag}")
        final = dict(after_a)
        final.update(acc)

        s0, s1, s2 = score(start), score(after_a), score(final)
        rows.append((vol, s0, s1, s2, n, n_a, nb, nc, len(acc)))
        print(f"vol{vol}: 起点 {100*s0/n:6.2f}%  A后 {100*s1/n:6.2f}%  "
              f"ABC后 {100*s2/n:6.2f}%  (A改{n_a} B报{nb} C立{nc} 采纳{len(acc)}, "
              f"{round(time.time()-t0,0)}s)", flush=True)
        (out / f"vol{vol}_{args.tag}_final.json").write_text(
            json.dumps({str(k): v for k, v in final.items()}, ensure_ascii=False),
            encoding="utf-8")

    tn = sum(r[4] for r in rows)
    tb = sum(r[1] for r in rows)
    ta = sum(r[3] for r in rows)
    print(f"\n合并：{100*tb/tn:.2f}% → {100*ta/tn:.2f}%")
    print(f"算术平均：{sum(100*r[1]/r[4] for r in rows)/len(rows):.2f}% → "
          f"{sum(100*r[3]/r[4] for r in rows)/len(rows):.2f}%")


if __name__ == "__main__":
    main()
