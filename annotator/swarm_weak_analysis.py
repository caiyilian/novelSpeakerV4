"""Where does the whole-book pass actually help? Analyse the weak-consensus subset."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"


def main() -> None:
    vol = int(sys.argv[1])
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    def canon(x: str) -> str:
        return resolve_label(x, reg) or x

    sw = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_swarm2.json").read_text(encoding="utf-8"))}
    wb = {r["d"]: r for r in json.loads(
        (WORK / "swarm" / f"vol{vol}_wb_full.json").read_text(encoding="utf-8"))}

    weak = [d for d in sw if max(sw[d]["votes"].values()) < 5]
    print(f"窗口弱共识 {len(weak)} 条")
    print(f"  基线对   {sum(1 for d in weak if canon(sw[d]['base']) == canon(gold[d]))}")
    print(f"  窗口版对 {sum(1 for d in weak if canon(sw[d]['winner']) == canon(gold[d]))}")
    print(f"  整卷版对 {sum(1 for d in weak if canon(wb[d]['winner']) == canon(gold[d]))}")
    both_wrong = [d for d in weak
                  if canon(wb[d]["winner"]) != canon(gold[d])
                  and canon(sw[d]["base"]) != canon(gold[d])]
    print(f"  两者都错 {len(both_wrong)}")
    agree_base = [d for d in weak if canon(wb[d]["winner"]) == canon(sw[d]["base"])]
    print(f"  整卷版与基线一致 {len(agree_base)}，其中对 "
          f"{sum(1 for d in agree_base if canon(wb[d]['winner']) == canon(gold[d]))}")


if __name__ == "__main__":
    main()
