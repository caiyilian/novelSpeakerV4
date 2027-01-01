"""在 ir2 的既有产物上，按"严格采纳"口径重算指标。

严格采纳的判据（只有满足才真正改动）：
  1. C 判「成立」；
  2. C 给的新标签与原标注**不同**（相同则不算改动，只算"确认无误"）；
  3. C 的新标签与 B 的举报一致（否则视为另起炉灶）。

同时报告宽口径（历史 98.50% 用的、含"虚采纳"）以便对照。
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
NON = "无人称引语"


def load_pipe(path: pathlib.Path) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    if not path.exists():
        return out
    for p in parse_pipe_lines(path.read_text(encoding="utf-8"), min_fields=2):
        if not p[0].upper().startswith("D"):
            continue
        try:
            out.setdefault(int(p[0][1:]), p[1:])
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
        n = len(gold)

        def cm(x: str) -> str:
            return resolve_label(x, reg) or x

        def score(lab: dict[int, str]) -> int:
            return sum(1 for d, g in gold.items()
                       if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

        start: dict[int, str] = {}
        for line in (ANN / "results" / f"baseline_vol{vol}_final" /
                     "raw_output.txt").read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
                except ValueError:
                    pass
        after_a = dict(start)
        arows = load_pipe(OUT / f"vol{vol}_ir2_A.txt")
        for d, ps in arows.items():
            if d in after_a and ps[0].strip():
                after_a[d] = ps[0].strip()

        b_map: dict[int, str] = {}
        for d, ps in load_pipe(OUT / f"vol{vol}_ir2_B.txt").items():
            b_map[d] = ps[0].strip()

        broad = dict(after_a)   # 历史口径
        strict = dict(after_a)  # 严格口径
        n_claim = n_dup = n_mismatch = n_accept = 0
        for d, ps in load_pipe(OUT / f"vol{vol}_ir2_C.txt").items():
            verdict = ps[0].strip()
            if verdict == "驳回" and len(ps) > 1 and ps[1].strip() == "成立":
                verdict = "成立"
            if verdict != "成立":
                continue
            lab = ps[1].strip() if len(ps) > 1 else ""
            if not lab or len(lab) > 12:
                lab = b_map.get(d, "")
            if not lab:
                continue
            n_claim += 1
            broad[d] = lab
            same = cm(lab) == cm(after_a.get(d, ""))
            if same:
                n_dup += 1      # 虚采纳：改成了同一个东西
            if b_map.get(d) and cm(b_map[d]) != cm(lab):
                n_mismatch += 1
                continue
            strict[d] = lab
            n_accept += 1

        s0, s1, sb, ss = score(start), score(after_a), score(broad), score(strict)
        rows.append((vol, s0, s1, sb, ss, n))
        print(f"vol{vol}: 起点 {100*s0/n:6.2f}%  A后 {100*s1/n:6.2f}%  "
              f"宽口径 {100*sb/n:6.2f}%  严格 {100*ss/n:6.2f}%   "
              f"(C成立{n_claim} 其中虚采纳{n_dup} 与B不一致{n_mismatch} 真采纳{n_accept})")

    tn = sum(r[5] for r in rows)
    print()
    for i, name in ((1, "起点"), (2, "A后"), (3, "宽口径(历史98.5)"), (4, "严格")):
        print(f"{name:18s} 加权 {100*sum(r[i] for r in rows)/tn:.2f}%   "
              f"等权 {sum(100*r[i]/r[5] for r in rows)/len(rows):.2f}%")


if __name__ == "__main__":
    main()
