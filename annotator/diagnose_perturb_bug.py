"""定位多轮扰动"采纳了却不生效"的代码 bug。

现象：轮0 B/C 采纳 53 条（含 D14/D24/D54 等明确正确的修正），
      但最终 `final` 与起点 0 处不同。

怀疑：parse_bc 里的 `b_sug.get(d, lab) == lab` 判定过严；
      或 votes 合并时 `freq >= 2` 的门槛把单轮采纳全丢了。
本脚本只做验证，不改代码。
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"


def read_pipe(path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[0].upper().startswith("D"):
            try:
                out[int(parts[0][1:])] = parts[1:]
            except ValueError:
                continue
    return out


def main() -> None:
    vol = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    out = WORK / "inline"
    for k in range(4):
        b = read_pipe(out / f"vol{vol}_pert{k}_B.txt")
        c = read_pipe(out / f"vol{vol}_pert{k}_C.txt")
        acc = {}
        for d, parts in c.items():
            if parts[0] != "成立":
                continue
            lab = parts[1] if len(parts) > 1 else ""
            if not lab or len(lab) > 12:
                lab = b.get(d, [""])[0]
            b_lab = b.get(d, [""])[0]
            if b_lab and lab and lab != b_lab:
                continue
            if lab:
                acc[d] = lab
        # 其中"真的改变了起点"的有几条
        real = {d: lab for d, lab in acc.items()
                if (resolve_label(lab, reg) or lab) !=
                (resolve_label(start.get(d, ""), reg) or start.get(d, ""))}
        print(f"轮{k}: C成立 {sum(1 for p in c.values() if p[0]=='成立')} "
              f"采纳 {len(acc)} 其中**改变了起点** {len(real)}")
        for d, lab in list(real.items())[:3]:
            print(f"    D{d} {start.get(d)} → {lab} (B={b.get(d,[''])[0]})")


if __name__ == "__main__":
    main()
