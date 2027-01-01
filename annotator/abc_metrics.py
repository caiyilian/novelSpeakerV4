"""计算 ABC（A→B→C）前后的五卷指标，口径统一。

起点：方案7（final）在答案 v2 上的预测
终点：同一批预测经过 ir2 的 A→B→C 之后的结果
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"


def load_raw(tag: str, vol: int) -> dict[int, str]:
    p = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


def read_pipe(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[0].upper().startswith("D"):
            try:
                out[int(parts[0][1:])] = parts[1:]
            except ValueError:
                continue
    return out


def main() -> None:
    rows = []
    for vol in range(1, 6):
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}

        def cm(x):
            return resolve_label(x, reg) or x

        start = load_raw("final", vol)
        a_path = WORK / "inline" / f"vol{vol}_ir2_A.json"
        after_a = {int(k): v for k, v in json.loads(a_path.read_text(encoding="utf-8")).items()}
        b_sug = {d: p[0] for d, p in read_pipe(
            WORK / "inline" / f"vol{vol}_ir2_B.txt").items()}
        final = dict(after_a)
        for d, parts in read_pipe(WORK / "inline" / f"vol{vol}_ir2_C.txt").items():
            if parts[0] != "成立":
                continue
            lab = parts[1] if len(parts) > 1 else ""
            if not lab or len(lab) > 12:
                lab = b_sug.get(d, "")
            if lab and b_sug.get(d, lab) == lab:
                final[d] = lab

        n = len(gold)
        s0 = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
        s1 = sum(1 for d, g in gold.items() if cm(after_a.get(d, "")) == cm(g))
        s2 = sum(1 for d, g in gold.items() if cm(final.get(d, "")) == cm(g))
        rows.append((vol, s0, s1, s2, n))
        print(f"vol{vol}: 起点 {100*s0/n:6.2f}%  A后 {100*s1/n:6.2f}%  "
              f"ABC后 {100*s2/n:6.2f}%  净 {100*(s2-s0)/n:+.2f}pp")

    tb = sum(r[1] for r in rows)
    ta = sum(r[3] for r in rows)
    tn = sum(r[4] for r in rows)
    print(f"\n合并（按条数加权）：{100*tb/tn:.2f}% → {100*ta/tn:.2f}% "
          f"（{ta-tb:+d} 条，{100*(ta-tb)/tn:+.2f}pp）")
    print(f"算术平均（各卷等权）："
          f"{sum(100*r[1]/r[4] for r in rows)/5:.2f}% → "
          f"{sum(100*r[3]/r[4] for r in rows)/5:.2f}%")
    # A 单独的效果
    ta_a = sum(r[2] for r in rows)
    print(f"（参考）只做 A：{100*ta_a/tn:.2f}%")


if __name__ == "__main__":
    main()
