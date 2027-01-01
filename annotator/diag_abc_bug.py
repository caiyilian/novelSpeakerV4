"""诊断：C 裁定「成立」后给出的标签，与原标注相同/不同的分布。

发现动机：ir2 那次 98.50% 里，C 大量判「成立」并给出与原标注相同的标签，
代码却把这些"虚采纳"计入改动量。本脚本量化该现象。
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


def rebuild_after_a(vol: int, tag: str) -> dict[int, str]:
    start: dict[int, str] = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    atxt = OUT / f"vol{vol}_{tag}_A.txt"
    if not atxt.exists():
        return start
    after = dict(start)
    for p2 in parse_pipe_lines(atxt.read_text(encoding="utf-8"), min_fields=2):
        if not p2[0].upper().startswith("D"):
            continue
        try:
            d = int(p2[0][1:])
        except ValueError:
            continue
        if d in after and p2[1].strip():
            after[d] = p2[1].strip()
    return after


def main() -> None:
    for vol in (1, 2, 3, 4, 5):
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

        def cm(x: str) -> str:
            return resolve_label(x, reg) or x

        for tag in ("ir2", "repro1"):
            atxt = OUT / f"vol{vol}_{tag}_A.txt"
            ctxt = OUT / (f"vol{vol}_{tag}_C.txt" if tag == "ir2"
                          else f"vol{vol}_vol{vol}-{tag}_C.txt")
            if not ctxt.exists():
                print(f"vol{vol} {tag}: 缺产物")
                continue
            after = rebuild_after_a(vol, tag) if atxt.exists() else {}
            n_up = n_nochange = n_dup = n_empty = 0
            for p in parse_pipe_lines(ctxt.read_text(encoding="utf-8"), min_fields=2):
                if not p[0].upper().startswith("D"):
                    continue
                if p[1].strip() != "成立":
                    continue
                try:
                    d = int(p[0][1:])
                except ValueError:
                    continue
                lab = p[2].strip() if len(p) > 2 else ""
                if not lab:
                    n_empty += 1
                    continue
                n_up += 1
                if cm(lab) == "无人称引语":
                    n_nochange += 1
                before = cm(after.get(d, ""))
                once = cm(after.get(d, ""))
                if once == cm(lab):
                    n_dup += 1
            print(f"vol{vol} {tag:7s}: 成立 {n_up:3d}  "
                  f"其中改判『无人称引语』 {n_nochange:3d} ({100*n_nochange/max(n_up,1):.0f}%)  "
                  f"与原标注完全相同 {n_dup:3d} ({100*n_dup/max(n_up,1):.0f}%)  无标签 {n_empty}")


if __name__ == "__main__":
    main()
