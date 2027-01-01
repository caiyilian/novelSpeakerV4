"""离线重算多轮扰动的最终效果（B/C 输出已在盘上，不用重跑模型）。

修掉键格式 bug 后，用已有的一轮 A/B/C 输出重新合并，看真实收益。
"""
from __future__ import annotations

import argparse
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--min-votes", type=int, default=2)
    args = ap.parse_args()

    vol = args.vol
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def canon(x):
        return resolve_label(x, reg) or x

    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(
            encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}

    def score(labels):
        return sum(1 for d, g in gold.items()
                   if d in labels and canon(labels[d]) == canon(g))

    print(f"vol{vol} 起点 {score(start)}/{len(gold)} = {100*score(start)/len(gold):.2f}%")

    votes: dict[int, list[str]] = {}
    for k in range(args.rounds):
        b = read_pipe(WORK / "inline" / f"vol{vol}_pert{k}_B.txt")
        c = read_pipe(WORK / "inline" / f"vol{vol}_pert{k}_C.txt")
        for d, parts in c.items():
            if parts[0] != "成立":
                continue
            lab = parts[1] if len(parts) > 1 else ""
            if not lab or len(lab) > 12:
                lab = b.get(d, [""])[0]
            if lab and b.get(d, [""])[0] in ("", lab):
                votes.setdefault(d, []).append(lab)

    for mv in (1, 2, 3):
        final = dict(start)
        for d, labs in votes.items():
            cnt = Counter(labs)
            top, freq = cnt.most_common(1)[0]
            if freq >= mv and canon(top) != canon(start.get(d, "")):
                final[d] = top
        ok = score(final)
        fix = sum(1 for d in votes if canon(final.get(d, "")) == canon(gold[d])
                  and canon(start.get(d, "")) != canon(gold[d]))
        brk = sum(1 for d in votes if canon(final.get(d, "")) != canon(gold[d])
                  and canon(start.get(d, "")) == canon(gold[d]))
        print(f"  多数门槛 >= {mv}: {ok}/{len(gold)} = {100*ok/len(gold):.2f}% "
              f"(修正 +{fix} 破坏 -{brk})")


if __name__ == "__main__":
    main()
