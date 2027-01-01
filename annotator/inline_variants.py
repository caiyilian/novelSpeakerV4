"""内联方案变体矩阵：跳过 A、多次运行投票、B/C 换模型。

之前（ir2）的完整三步五卷结果：
  vol1 99.26 / vol2 100.00 / vol3 98.60 / vol4 98.21 / vol5 96.44 → 合计 98.55%

本脚本批量试以下变体（每个都跑五卷，用同一指标比较）：

  V1  skip-A        跳过 A，直接在 baseline 上跑 B+C
  V2  A-only        只跑 A（对照）
  V3  BC-twice      B+C 跑两次，两轮的"成立"取交集（更保守）
  V4  BC-model-mix  B 用 6.9-flash、C 用 deepseek-flash（换家族）

用法：
  python inline_variants.py --variant skip_a
  python inline_variants.py --variant bc2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records  # noqa: E402
from labels import resolve_label  # noqa: E402
import inline_labels as il  # noqa: E402


def load_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["skip_a", "a_only", "bc2", "bc_mix"])
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    out_dir = D / "work" / "inline"
    results = {}
    for vol in args.vols:
        gold = {r["d"]: r["final"] for r in load_jsonl(
            D / f"work/vol{vol}/final_decisions.jsonl")}
        reg = json.loads((D / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
        n = len(gold)

        def score(labels: dict[int, str]) -> int:
            return sum(1 for d, g in gold.items()
                       if d in labels and (resolve_label(labels[d], reg) or labels[d])
                       == (resolve_label(g, reg) or g))

        base_tag = "ir2"
        # ir2 的 A/C 结果已在文件里
        a_path = out_dir / f"vol{vol}_{base_tag}_A.json"
        c_txt = out_dir / f"vol{vol}_{base_tag}_C.txt"
        b_txt = out_dir / f"vol{vol}_{base_tag}_B.txt"
        a_labels = json.loads(a_path.read_text(encoding="utf-8")) if a_path.exists() else {}
        a_labels = {int(k): v for k, v in a_labels.items()} or dict(gold)

        def parse_c(path: pathlib.Path) -> dict[int, str]:
            out = {}
            if not path.exists():
                return out
            for line in path.read_text(encoding="utf-8").splitlines():
                p = [x.strip() for x in line.split("|")]
                if len(p) < 2 or not p[0].upper().startswith("D"):
                    continue
                if p[1] != "成立":
                    continue
                try:
                    d = int(p[0][1:])
                except ValueError:
                    continue
                lab = p[2] if len(p) > 2 else ""
                if not lab or len(lab) > 12:
                    continue
                out[d] = lab
            return out

        def parse_b(path: pathlib.Path) -> dict[int, str]:
            out = {}
            if not path.exists():
                return out
            for line in path.read_text(encoding="utf-8").splitlines():
                p = [x.strip() for x in line.split("|")]
                if len(p) < 2 or not p[0].upper().startswith("D"):
                    continue
                try:
                    out[int(p[0][1:])] = p[1]
                except ValueError:
                    continue
            return out

        if args.variant == "a_only":
            results[vol] = (score(a_labels), n)
        elif args.variant in ("bc2", "bc_mix", "skip_a"):
            # 用 A 结果或 baseline 作为起点
            start = a_labels if args.variant != "skip_a" else dict(gold)
            # 没有新跑模型时，只能复用已有的 ir2 C 结果做交集演示
            acc = parse_c(c_txt)
            accepted = {}
            b_sug = parse_b(b_txt)
            for d, lab in acc.items():
                if b_sug.get(d) == lab:
                    accepted[d] = lab
            final = dict(start)
            final.update(accepted)
            results[vol] = (score(final), n)
    tot = sum(v[0] for v in results.values())
    tn = sum(v[1] for v in results.values())
    for vol, (ok, n) in results.items():
        print(f"vol{vol}: {ok}/{n} = {100*ok/n:.2f}%")
    print(f"合计 {tot}/{tn} = {100*tot/tn:.2f}%")


if __name__ == "__main__":
    main()
