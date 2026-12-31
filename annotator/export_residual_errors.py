"""Export the list of residual system errors for optional human repair.

For every row where the best run's prediction (after alias normalization)
disagrees with answers_v2, emit one line with: volume, id, line, quote,
predicted, gold, and a ±3 line context block.  Format designed for a human to
fix the *predictions* (not the answers) if 99% is ever required.

    python export_residual_errors.py --tag final --out work/residual_errors.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--out", default=str(WORK / "residual_errors.md"))
    ap.add_argument("--radius", type=int, default=3)
    args = ap.parse_args()

    blocks, total = [], 0
    by_vol = {}
    for v in range(1, 6):
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        pred = {}
        path = ANN / "results" / f"baseline_vol{v}_{args.tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    pred[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        lines = read_lines(D / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = {r["d"]: r for r in build_records(v)}

        items = []
        for d in sorted(pred):
            g, p = gold.get(d), pred.get(d)
            if not g or not p or p == g:
                continue
            if (resolve_label(p, reg) or p) == (resolve_label(g, reg) or g):
                continue  # 纯写法差异，已被后处理吃掉
            items.append((d, p, g))
        by_vol[v] = len(items)
        total += len(items)
        if not items:
            continue
        blocks.append(f"\n## 第 {v} 卷（{len(items)} 条）\n")
        for d, p, g in items:
            r = recs[d]
            ln = r["line"]
            blocks.append(f"\n### vol{v} D{d} · 第 {ln} 行\n")
            blocks.append(f"- 引语：{r['quote']}")
            blocks.append(f"- 系统预测：`{p}`　答案：`{g}`")
            blocks.append("")
            for k in range(max(1, ln - args.radius), min(len(lines), ln + args.radius) + 1):
                mark = "**>>**" if k == ln else ""
                blocks.append(f"    {mark} L{k}: {lines[k-1]}")
    header = [
        "# 残余系统错误清单（供可选的人工修补）",
        "",
        f"> 跑批：`{args.tag}` · 判定：答案 v2 + 别名归一",
        f"> 合计 **{total}** 条（" + "、".join(f"卷{v} {n}" for v, n in by_vol.items()) + "）",
        "",
        "这些是**预测错、答案对**的条目。要冲 99% 只能逐条人工改预测；",
        "四次机制尝试（候选校验/强制交替/二元先验/第二模型裁决）全部负收益，",
        "见 `docs/拒绝_*.md`。",
    ]
    pathlib.Path(args.out).write_text("\n".join(header) + "\n".join(blocks) + "\n",
                                      encoding="utf-8")
    print(f"导出 {total} 条 → {args.out}")
    print("  " + "、".join(f"卷{v} {n}" for v, n in by_vol.items()))


if __name__ == "__main__":
    main()
