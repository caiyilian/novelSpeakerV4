"""Score a partial cont_agent run against answers_v2 (for prompt A/B tests)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN))
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))

from labels import resolve_label  # noqa: E402

WORK = ANN.parent / "work"


def score(vol: int, tag: str) -> dict:
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    rows = [l for l in path.read_text(encoding="utf-8").splitlines() if "|" in l]
    ok = n = 0
    wrong = []
    for line in rows:
        did, lab = line.split("|", 1)
        d = int(did.lstrip("D"))
        if d not in gold or not lab.strip():
            continue  # --start/--end runs leave earlier ids blank; skip them
        n += 1
        pred = resolve_label(lab.strip(), reg) or lab.strip()
        if pred == gold[d]:
            ok += 1
        else:
            wrong.append({"d": d, "pred": lab.strip(), "gold": gold[d]})
    return {"n": n, "ok": ok, "acc": round(100 * ok / max(n, 1), 2), "wrong": wrong}


if __name__ == "__main__":
    vol, tag = int(sys.argv[1]), sys.argv[2]
    r = score(vol, tag)
    print(f"vol{vol} {tag}: {r['ok']}/{r['n']} = {r['acc']}%")
    for w in r["wrong"][:15]:
        print("  D%(d)d pred=%(pred)s gold=%(gold)s" % w)
