"""逐条追踪：某条引语在 A → B → C 各阶段分别被判成什么。"""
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
    vol = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    round_no = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ids = [int(x) for x in sys.argv[3:]] or [14, 24, 34]
    out = WORK / "inline"
    a = {int(k): v for k, v in json.loads(
        (out / f"vol{vol}_pert{round_no}_A.json").read_text(encoding="utf-8")).items()}
    b = read_pipe(out / f"vol{vol}_pert{round_no}_B.txt")
    c = read_pipe(out / f"vol{vol}_pert{round_no}_C.txt")
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    for d in ids:
        print(f"D{d}: A={a.get(d)} | B={b.get(d)} | C={c.get(d)} | gold={gold.get(d)}")


if __name__ == "__main__":
    main()
