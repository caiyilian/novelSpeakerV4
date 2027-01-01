"""统一评测 CLI —— 后续所有实验的唯一打入口径。

设计动机
--------
本轮已经吃过一次教训：同一批数据用不同脚本算，能算出 98.5% 和 95.21% 两个结论，
而差异来自"同一个人的不同称呼算不算对""C 判成立的条目要不要真的落标签"这类口径分歧。
所以把口径写死在一处，任何人、任何实验都只能走这里。

三口径
------
- 严格 (strict)       : 输出字符串与答案字符串完全相等
- 归属 (attribution)  : 两侧都归一到实体 ID 后相等（别名/敬称合并，但不做泛称合并）
- 归一后 (normalized) : 输出先过生产后处理 normalize_labels，再按归属比 —— **主指标**

用法
----
    # 评一份预测文件
    python -m annotator.eval_cli --pred work/inline/vol3_fix1_final.json --vols 3

    # 评 raw_output.txt 格式（一行 D编号|标签）
    python -m annotator.eval_cli --pred annotator/results/baseline_vol3_final/raw_output.txt --vols 3

    # 五卷一起评，输出 markdown 表格
    python -m annotator.eval_cli --pred-pattern "work/inline/vol{v}_fix1_final.json" --vols 1 2 3 4 5 --markdown

    # 与另一份预测做逐条 diff，输出分歧清单
    python -m annotator.eval_cli --pred A.json --baseline B.json --vols 3 --diff-out work/diff.json

输出
----
默认打印表格；--json 输出机器可读；--markdown 输出可直接贴进文档的表格。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Iterable

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"
NON_PERSON = "无人称引语"
PIPE_RE = re.compile(r"^\s*D?(\d+)\s*\|\s*(.+?)\s*$")


# ---------------------------------------------------------------- 数据装载


def load_gold(vol: int) -> dict[int, str]:
    """答案 v2：work/volN/final_decisions.jsonl，字段 d / final。"""
    path = WORK / f"vol{vol}" / "final_decisions.jsonl"
    out: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[int(r["d"])] = r["final"]
    return out


def load_registry(vol: int) -> dict:
    return json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))


def load_pred(path: pathlib.Path) -> dict[int, str]:
    """支持三种格式：JSON dict、JSONL（含 d/final）、一行 D编号|标签。"""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()

    # JSON（单对象）
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                out = {}
                for k, v in obj.items():
                    try:
                        out[int(str(k).lstrip("D").lstrip("0") or "0")] = str(v).strip()
                    except ValueError:
                        continue
                if out:
                    return out
        except json.JSONDecodeError:
            pass

    # JSONL
    out: dict[int, str] = {}
    jsonl_ok = True
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                r = json.loads(s)
            except json.JSONDecodeError:
                jsonl_ok = False
                break
            d = r.get("d")
            lab = r.get("final") or r.get("label") or r.get("pred")
            if d is not None and lab:
                out[int(str(d).lstrip("D").lstrip("0") or "0")] = str(lab).strip()
        else:
            jsonl_ok = False
            break
    if jsonl_ok and out:
        return out

    # 一行 D编号|标签 （raw_output.txt 风格）
    out = {}
    for line in text.splitlines():
        m = PIPE_RE.match(line)
        if not m:
            continue
        key = m.group(1).lstrip("0") or "0"
        out[int(key)] = m.group(2).strip()
    if not out:
        raise SystemExit(f"无法解析预测文件：{path}")
    return out


# ---------------------------------------------------------------- 三口径


def make_cm(reg: dict):
    """归属口径：只做**实体**归一（别名 / 敬称前缀），不做非人物统一。

    判据：预测的人和答案的人是同一个实体。
    「无人称引语」与「拟声」「环境声」在这口径下**不**视为相同 —— 那是分类问题，不是归属问题。
    """
    mapping = reg.get("label_map") or {}
    entities = {c["canonical"] for c in reg.get("characters", [])}
    specials = set(reg.get("special_labels") or []) | {NON_PERSON}

    def cm(x: str) -> str:
        if not x:
            return ""
        x = x.strip()
        if x in specials:
            return x                      # 非人物类不做合并
        if x in mapping:
            return mapping[x]
        if x in entities:
            return x
        for suf in ("先生", "小姐", "大人", "阁下", "夫人", "女士", "老板"):
            if x.endswith(suf) and len(x) > len(suf):
                head = x[: -len(suf)]
                if head in entities:
                    return head
                break
        return x
    return cm


def make_normalizer(reg: dict, vol: int):
    """归一后口径：过生产后处理的 resolve()，它第一步就做非人物统一（canon_np）。"""
    try:
        import normalize_labels as nl  # type: ignore
        table = nl.load_table(vol)

        def norm(x: str) -> str:
            if not x:
                return ""
            can, _rule = nl.resolve(x, table)
            return can or x
        return norm, False
    except Exception:
        cm = make_cm(reg)

        def norm_fallback(x: str) -> str:
            return cm(x)
        return norm_fallback, True


def score(pred: dict[int, str], gold: dict[int, str], reg: dict,
          vol: int | None = None) -> dict:
    cm = make_cm(reg)
    norm_fn, degraded = make_normalizer(reg, vol) if vol else (cm, True)
    n = len(gold)
    strict = attr = norm = 0
    missing = 0
    wrong: list[tuple[int, str, str]] = []
    for d, g in gold.items():
        p = pred.get(d)
        if not p:
            missing += 1
            wrong.append((d, g, "<缺失>"))
            continue
        if p == g:
            strict += 1
        a_ok = cm(p) == cm(g)
        n_ok = norm_fn(p) == norm_fn(g)
        if a_ok:
            attr += 1
        if n_ok:
            norm += 1
        else:
            wrong.append((d, g, p))
    return {
        "n": n,
        "strict": strict,
        "attribution": attr,
        "normalized": norm,
        "missing": missing,
        "wrong": wrong,
        "degraded_normalizer": degraded,
        "strict_pct": 100 * strict / n if n else 0.0,
        "attribution_pct": 100 * attr / n if n else 0.0,
        "normalized_pct": 100 * norm / n if n else 0.0,
    }


# ---------------------------------------------------------------- 输出


def fmt_row(name: str, r: dict) -> str:
    return (f"{name:>10s} {r['n']:>6d} {r['strict_pct']:>8.2f}% "
            f"{r['attribution_pct']:>8.2f}% {r['normalized_pct']:>8.2f}%")


HEADER = f"{'':>10s} {'条数':>6s} {'严格':>9s} {'归属':>9s} {'归一后':>9s}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=pathlib.Path, help="单个预测文件")
    ap.add_argument("--pred-pattern", help="按卷生成路径的模板，用 {v} 占位")
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--baseline", type=pathlib.Path, help="对照预测，用于算增量")
    ap.add_argument("--diff-out", type=pathlib.Path, help="输出逐条分歧 JSON")
    ap.add_argument("--top-wrong", type=int, default=0, help="打印前 N 条错误")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    if not args.pred and not args.pred_pattern:
        raise SystemExit("需要 --pred 或 --pred-pattern")

    rows = []
    all_pred: dict[int, dict[int, str]] = {}
    for vol in args.vols:
        p = args.pred if args.pred else pathlib.Path(
            args.pred_pattern.format(v=vol))
        if not p.exists():
            print(f"[跳过] vol{vol}: {p} 不存在", file=sys.stderr)
            continue
        gold = load_gold(vol)
        reg = load_registry(vol)
        pred = load_pred(p)
        r = score(pred, gold, reg, vol)
        rows.append((vol, r))
        all_pred[vol] = pred

        if args.baseline:
            b = args.baseline
            bp = pathlib.Path(str(b).format(v=vol)) if "{v}" in str(b) else b
            if bp.exists():
                rb = score(load_pred(bp), gold, reg, vol)
                print(fmt_row(f"vol{vol} 基线", rb))
        if args.top_wrong:
            for d, g, pr in r["wrong"][: args.top_wrong]:
                print(f"    ✗ D{d}: 答案={g}  预测={pr}")
        print(fmt_row(f"vol{vol}", r))

    if not rows:
        raise SystemExit("没有可评的卷")

    tn = sum(r["n"] for _, r in rows)
    agg = {k: sum(r[k] for _, r in rows) for k in
           ("strict", "attribution", "normalized", "missing")}
    weighted = {f"{k}_pct": 100 * agg[k] / tn for k in
                ("strict", "attribution", "normalized")}
    equal = {f"{k}_pct": sum(r[f"{k}_pct"] for _, r in rows) / len(rows) for k in
             ("strict", "attribution", "normalized")}

    print()
    if args.markdown:
        print("| 卷 | 条数 | 严格 | 归属 | 归一后 |")
        print("|---|---:|---:|---:|---:|")
        for vol, r in rows:
            print(f"| {vol} | {r['n']} | {r['strict_pct']:.2f}% | "
                  f"{r['attribution_pct']:.2f}% | {r['normalized_pct']:.2f}% |")
        print(f"| **加权** | **{tn}** | **{weighted['strict_pct']:.2f}%** | "
              f"**{weighted['attribution_pct']:.2f}%** | "
              f"**{weighted['normalized_pct']:.2f}%** |")
        print(f"| 等权 | | {equal['strict_pct']:.2f}% | "
              f"{equal['attribution_pct']:.2f}% | {equal['normalized_pct']:.2f}% |")
    else:
        print(f"{'加权':>10s} {tn:>6d} {weighted['strict_pct']:>8.2f}% "
              f"{weighted['attribution_pct']:>8.2f}% {weighted['normalized_pct']:>8.2f}%")
        print(f"{'等权':>10s} {'':>6s} {equal['strict_pct']:>8.2f}% "
              f"{equal['attribution_pct']:>8.2f}% {equal['normalized_pct']:>8.2f}%")

    if args.diff_out:
        out = {str(v): [{"d": d, "gold": g, "pred": p} for d, g, p in r["wrong"]]
               for v, r in rows}
        args.diff_out.parent.mkdir(parents=True, exist_ok=True)
        args.diff_out.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
        total_wrong = sum(len(r["wrong"]) for _, r in rows)
        print(f"\n分歧 {total_wrong} 条 → {args.diff_out}")

    if args.json:
        print(json.dumps({
            "rows": [{"vol": v, **{k: r[k] for k in
                                   ("n", "strict_pct", "attribution_pct",
                                    "normalized_pct", "missing")}}
                     for v, r in rows],
            "weighted": weighted, "equal": equal,
        }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
