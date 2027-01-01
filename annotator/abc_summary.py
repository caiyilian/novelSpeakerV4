"""汇总修复后多轮复现的结果：均值 ± 极差，而不是单次数字。

读取 abc_repro.py --tag fixN 的产物（volN_fixM_A.txt / final.json），
按三口径中的"归一后"口径统一打分。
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
from sens_client import parse_pipe_lines  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"


def load_start(vol: int) -> dict[int, str]:
    out = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" /
                 "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    vols = (3, 4, 5)
    runs = (1, 2, 3)
    gold_all: dict[int, dict[int, str]] = {}
    reg_all: dict[int, dict] = {}
    for v in vols:
        gold_all[v] = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}
        reg_all[v] = json.loads((WORK / f"vol{v}" / "registry.json").read_text(
            encoding="utf-8"))

    print(f"{'run':6s}" + "".join(f"{'vol'+str(v):>12s}" for v in vols)
          + f"{'加权':>10s}{'等权':>10s}")
    table = {}
    for run in runs:
        cells, wsum, nsum, eqs = [], 0, 0, []
        for v in vols:
            gold, reg = gold_all[v], reg_all[v]

            def cm(x: str, reg=reg) -> str:
                return resolve_label(x, reg) or x

            start = load_start(v)
            after_a = dict(start)
            for p in parse_pipe_lines((OUT / f"vol{v}_fix{run}_A.txt").read_text(
                    encoding="utf-8"), min_fields=2):
                if not p[0].upper().startswith("D"):
                    continue
                try:
                    d = int(p[0][1:])
                except ValueError:
                    continue
                if d in after_a and p[1].strip():
                    after_a[d] = p[1].strip()
            final = {int(k): x for k, x in json.loads(
                (OUT / f"vol{v}_fix{run}_final.json").read_text(
                    encoding="utf-8")).items()}

            def sc(lab: dict[int, str]) -> int:
                return sum(1 for d, g in gold.items()
                           if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

            n = len(gold)
            s0, s1, s2 = sc(start), sc(after_a), sc(final)
            cells.append(f"{100*s2/n:6.2f}%({s2-s0:+d})")
            table[(run, v)] = (s0, s1, s2, n)
            wsum += s2
            nsum += n
            eqs.append(100 * s2 / n)
        print(f"fix{run:<3d}" + "".join(f"{c:>12s}" for c in cells)
              + f"{100*wsum/nsum:9.2f}%{sum(eqs)/len(eqs):9.2f}%")

    print()
    print("=== 三轮汇总 ===")
    for v in vols:
        s2s = [table[(r, v)][2] for r in runs]
        n = table[(runs[0], v)][3]
        pcts = [100 * s / n for s in s2s]
        s0 = table[(runs[0], v)][0]
        print(f"vol{v}: 起点 {100*s0/n:6.2f}%  ABC {min(pcts):6.2f}% ~ {max(pcts):6.2f}%  "
              f"均值 {sum(pcts)/len(pcts):6.2f}%  极差 {max(pcts)-min(pcts):4.2f}pp")
    tot = [100 * sum(table[(r, v)][2] for v in vols) /
           sum(table[(r, v)][3] for v in vols) for r in runs]
    s0w = 100 * sum(table[(runs[0], v)][0] for v in vols) / \
        sum(table[(runs[0], v)][3] for v in vols)
    print(f"加权：起点 {s0w:.2f}%  ABC {min(tot):.2f}% ~ {max(tot):.2f}%  "
          f"均值 {sum(tot)/len(tot):.2f}%  极差 {max(tot)-min(tot):.2f}pp")


if __name__ == "__main__":
    main()
