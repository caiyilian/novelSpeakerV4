"""导出"是不是对白"这条线的 72 条争议（25 FP + 47 FN），带原文上下文，供人工定口径。

背景（sota 已量化）
------------------
基线预测 vs gold 在"无人称引语"上的分歧：
  FP  25 条：gold=人物，基线判无人称
  FN  47 条：gold=无人称，基线判了人物
这 72 条里"至少 25 条是约定之争"——按项目规则该判无人称，gold 却给了人。

定口径前必须看清每一条属于哪类现象，不能笼统"选一个口径"。

本脚本只导出，不改任何数据。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, read_lines, build_records, volume_dir  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"
NON = "无人称引语"
OUT = WORK / "_unperson_dispute"


def load_start(vol: int) -> dict[int, str]:
    out: dict[int, str] = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


# 现象分类的正则（用于自动初判，人工复核前先分组）
PATTERNS = {
    "群体叫卖/人群呼声": ("交错", "此起彼落", "吆喝", "叫卖", "呼声", "喊声", "人声"),
    "转述/心意（未说出口）": ("意思或许", "觉得", "心想", "打算", "想必", "或许", "可能",
                              "仿佛", "似乎", "希望"),
    "被谈论的词句": ("所谓", "这句", "这两个字", "称呼", "名为", "形容", "说法"),
    "拟声/物体声": ("的一声", "发出", "响起", "啪", "叩", "咚", "唰"),
    "神态字幕": ("一副", "表情", "眼神", "模样", "仿佛"),
}


def classify(quote: str, ctx: str) -> str:
    for name, keys in PATTERNS.items():
        if any(k in ctx or k in quote for k in keys):
            return name
    return "未归类"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for vol in range(1, 6):
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
        lines = read_lines(volume_dir(vol) / "novel.txt")
        recs = build_records(vol)
        line_of = {int(r["d"]): r["line"] for r in recs}
        quote_of = {int(r["d"]): (r.get("quote") or "") for r in recs}
        start = load_start(vol)

        def cm(x: str) -> str:
            return resolve_label(x, reg) or x

        for d, g in gold.items():
            p = start.get(d)
            if not p:
                continue
            is_gold_non = cm(g) == NON
            is_pred_non = cm(p) == NON
            if is_gold_non == is_pred_non:
                continue
            ln = line_of.get(d)
            if not ln:
                continue
            ctx = " / ".join(lines[max(0, ln - 2): ln + 1])
            kind = "FP" if is_pred_non else "FN"
            rows.append({
                "kind": kind,
                "vol": vol,
                "d": d,
                "line": ln,
                "gold": g,
                "pred": p,
                "quote": quote_of.get(d, ""),
                "ctx": ctx.strip()[:160],
                "auto_class": classify(quote_of.get(d, ""), ctx),
            })

    fp = [r for r in rows if r["kind"] == "FP"]
    fn = [r for r in rows if r["kind"] == "FN"]
    print(f"争议合计 {len(rows)} 条：FP {len(fp)} / FN {len(fn)}\n")

    for label, group in (("FP（gold=人物，基线判无人称）", fp),
                         ("FN（gold=无人称，基线判了人物）", fn)):
        print(f"=== {label} ===")
        dist = Counter(r["auto_class"] for r in group)
        for k, c in dist.most_common():
            print(f"  {k:22s} {c:3d}")
        print()

    (OUT / "dispute.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # 逐条写 markdown 供人工看
    md = ["# 72 条「是不是对白」争议清单（待定口径）\n"]
    for label, group in (("FP：gold=人物，基线判无人称", fp),
                         ("FN：gold=无人称，基线判了人物", fn)):
        md.append(f"\n## {label}（{len(group)} 条）\n")
        md.append("| 卷 | D | 行 | gold | pred | 引语 | 上文 | 自动分类 |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in group:
            q = r["quote"].replace("|", "／")[:40]
            c = r["ctx"].replace("|", "／")[:60]
            md.append(f"| {r['vol']} | {r['d']} | {r['line']} | {r['gold']} | "
                      f"{r['pred']} | {q} | {c} | {r['auto_class']} |")
    (OUT / "dispute.md").write_text("\n".join(md), encoding="utf-8")
    print(f"明细 -> {OUT / 'dispute.md'}")


if __name__ == "__main__":
    main()
