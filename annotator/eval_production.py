"""生产健康度口径 —— 与 eval_cli 的三口径**并存**，不改主指标。

为什么需要它
------------
`eval_cli` 的严格口径 = 「输出原始字符串 == 答案字符串」，用来诊断**归一表覆盖度**
（这是它的设计初衷，见 docs/reviews/评测口径统一_2027-01-01.md）。

但下游 TTS 是**按字面标签匹配音色**的：输出写「老板」而答案是「摊贩老板」，
统计上只是"用词差异"，落到生产就是**配错音色**。P11 已量化：卷5 严格 81.29%
vs 归属 96.98%，差 15.69pp 全是写法差异。

所以这里单独给一个**生产口径**：
    production_readiness = 「把输出过一遍 canon() 之后 == 答案」的比例
即"这份产物能不能不经人工改名、直接喂给下游"。

它与归属口径的差值 = **改名开销**（一个可优化的工程量，不是模型能力问题）。

四栏并列展示（主指标仍是归属）：
    严格(原始)   诊断归一表覆盖度      不能 canon，否则失去诊断力
    归属          主指标：人认对没
    归一后        过生产后处理 resolve()
    生产口径      canon 后严格          衡量能否直喂 TTS

用法
----
    python -m annotator.eval_production --vols 1 2 3 4 5
    python -m annotator.eval_production --pred work/x.json --vols 3
    python -m annotator.eval_production --pred-pattern "annotator/results/baseline_vol{v}_final/raw_output.txt"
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

from eval_cli import (load_gold, load_pred, load_registry,  # noqa: E402
                      make_cm, make_normalizer)
from labels import canon  # noqa: E402

DEFAULT_PATTERN = "annotator/results/baseline_vol{v}_final/raw_output.txt"


def score_four(pred: dict[int, str], gold: dict[int, str], reg: dict,
               vol: int) -> dict:
    cm = make_cm(reg)
    norm_fn, _ = make_normalizer(reg, vol)
    n = len(gold)
    st = at = nm = pr = 0
    rename_only: list[tuple[int, str, str, str]] = []
    for d, g in gold.items():
        p = pred.get(d, "")
        if p == g:
            st += 1
        if cm(p) == cm(g):
            at += 1
        if norm_fn(p) == norm_fn(g):
            nm += 1
        cp = canon(p, reg)
        if cp == g:
            pr += 1
        # 归属对、但字面不一致 → 这批就是"改名开销"
        if cm(p) == cm(g) and cp != g:
            rename_only.append((d, p, cp, g))
    return {
        "n": n, "strict": st, "attr": at, "normalized": nm,
        "production": pr, "rename_only": rename_only,
        "strict_pct": 100 * st / n if n else 0.0,
        "attr_pct": 100 * at / n if n else 0.0,
        "norm_pct": 100 * nm / n if n else 0.0,
        "prod_pct": 100 * pr / n if n else 0.0,
        # 改名开销 = 归属对但字面不可直喂
        "rename_gap_pp": (100 * (at - pr) / n) if n else 0.0,
    }


HEADER = (f"{'卷':>4} {'条数':>6} {'严格(原始)':>11} {'归属(主)':>10} "
          f"{'归一后':>9} {'生产口径':>10} {'改名开销':>10}")


def fmt(vol, r) -> str:
    return (f"{vol:>4} {r['n']:>6} {r['strict_pct']:>10.2f}% {r['attr_pct']:>9.2f}% "
            f"{r['norm_pct']:>8.2f}% {r['prod_pct']:>9.2f}% "
            f"{r['rename_gap_pp']:>9.2f}pp")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=pathlib.Path)
    ap.add_argument("--pred-pattern", default=DEFAULT_PATTERN)
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--top-rename", type=int, default=0,
                    help="打印改名开销的前 N 条（pred / canon / gold）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    rows = []
    rename_all: list[tuple[int, int, str, str, str]] = []
    for vol in args.vols:
        p = args.pred if args.pred else pathlib.Path(
            args.pred_pattern.format(v=vol))
        if not p.exists():
            print(f"[跳过] vol{vol}: {p} 不存在", file=sys.stderr)
            continue
        gold = load_gold(vol)
        reg = load_registry(vol)
        pred = load_pred(p)
        r = score_four(pred, gold, reg, vol)
        rows.append((vol, r))
        for d, pp, cp, gg in r["rename_only"]:
            rename_all.append((vol, d, pp, cp, gg))

    if not rows:
        raise SystemExit("没有可评的卷")

    tot = {k: sum(r[k] for _, r in rows)
           for k in ("n", "strict", "attr", "normalized", "production")}

    if args.json:
        print(json.dumps({"vols": [{"vol": v, **{k: val for k, val in r.items()
                                                if k != "rename_only"}}
                                   for v, r in rows],
                          "total": tot}, ensure_ascii=False, indent=1))
        return

    if args.markdown:
        print("| 卷 | 条数 | 严格(原始) | 归属(主) | 归一后 | 生产口径 | 改名开销 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for v, r in rows:
            print(f"| {v} | {r['n']} | {r['strict_pct']:.2f}% | {r['attr_pct']:.2f}% "
                  f"| {r['norm_pct']:.2f}% | {r['prod_pct']:.2f}% "
                  f"| {r['rename_gap_pp']:.2f}pp |")
        n = tot["n"]
        print(f"| **加权** | **{n}** | **{100*tot['strict']/n:.2f}%** "
              f"| **{100*tot['attr']/n:.2f}%** | **{100*tot['normalized']/n:.2f}%** "
              f"| **{100*tot['production']/n:.2f}%** "
              f"| **{100*(tot['attr']-tot['production'])/n:.2f}pp** |")
    else:
        print(HEADER)
        for v, r in rows:
            print(fmt(v, r))
        n = tot["n"]
        print(f"{'加权':>4} {n:>6} {100*tot['strict']/n:>10.2f}% "
              f"{100*tot['attr']/n:>9.2f}% {100*tot['normalized']/n:>8.2f}% "
              f"{100*tot['production']/n:>9.2f}% "
              f"{100*(tot['attr']-tot['production'])/n:>9.2f}pp")
        print("\n口径说明：")
        print("  严格(原始)   诊断归一表覆盖度 —— 刻意**不** canon，否则失去诊断力")
        print("  归属(主)     主指标：人认对没（别名/敬称合并，不做泛称合并）")
        print("  归一后       过生产后处理 normalize_labels.resolve()")
        print("  生产口径     canon 后严格 = 能否不经人工改名直接喂下游 TTS")
        print("  改名开销     归属 − 生产口径 = 需要人工改名的比例（工程量，非模型问题）")

    if args.top_rename and rename_all:
        print(f"\n改名开销明细（前 {args.top_rename} 条，共 {len(rename_all)} 条）：")
        for vol, d, pp, cp, gg in rename_all[:args.top_rename]:
            print(f"  v{vol} D{d}: pred={pp!r} → canon={cp!r}，gold={gg!r}")


if __name__ == "__main__":
    main()
