"""通用：评估某个"改动建议文件"的修正/破坏。

支持格式：
  {"fixes": {"12": "罗伦斯", ...}, ...}           （conf2）
  {"12": ["改", "罗伦斯", "理由"], ...}            （trace 式）
用法：python eval_fixes.py --vol 4 --file work/inline/vol4_conf2.json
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

WORK = D / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, required=True)
    ap.add_argument("--file", type=pathlib.Path, required=True)
    ap.add_argument("--start-tag", default="final")
    args = ap.parse_args()

    vol = args.vol
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def cm(x):
        return resolve_label(x, reg) or x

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

    data = json.loads(args.file.read_text(encoding="utf-8"))
    fixes = data.get("fixes") if isinstance(data, dict) and "fixes" in data else data
    fix = brk = neu = 0
    for k, v in fixes.items():
        d = int(k)
        lab = v if isinstance(v, str) else (v[1] if len(v) > 1 else "")
        if not lab or len(lab) > 12:
            continue
        was_ok = cm(start.get(d, "")) == cm(gold[d])
        now_ok = cm(lab) == cm(gold[d])
        if now_ok and not was_ok:
            fix += 1
        elif was_ok and not now_ok:
            brk += 1
        else:
            neu += 1
    base = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
    n = len(gold)
    print(f"{args.file.name}: 建议 {len(fixes)} 条 → 修正 +{fix} 破坏 -{brk} 无变化 {neu}")
    print(f"  起点 {base}/{n} = {100*base/n:.2f}% → 采纳后 "
          f"{(base+fix-brk)}/{n} = {100*(base+fix-brk)/n:.2f}%")


if __name__ == "__main__":
    main()
