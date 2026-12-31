"""Replay the verifier's choices through verify_guard (no model calls).

The candidate logs already contain what the verifier picked; re-running the
mechanical guard offline tells us how much of the regression it would block.
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines, ROOT  # noqa: E402
from labels import resolve_label  # noqa: E402
import verify_guard  # noqa: E402


def main() -> None:
    vol = int(sys.argv[1])
    tag = sys.argv[2]
    gold = {}
    for line in (ROOT / f"work/vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    reg = json.loads((ROOT / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
    lines = read_lines(ROOT / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = {r["d"]: r for r in build_records(vol)}

    log = json.loads((ANN / "results" / f"baseline_vol{vol}_{tag}" /
                      "candidate_log.json").read_text(encoding="utf-8"))

    base_ok = kept_ok = only_guard_ok = 0
    n = 0
    rejected = []
    for row in log:
        d = row["d"]
        if d not in gold:
            continue
        n += 1
        base = row["base"]
        picked = row.get("chosen") if row["rule"] == "verify" else base
        accepted, why = verify_guard.should_accept(
            picked, base, recs[d]["line"], lines, reg)

        def ok(lab):
            return (resolve_label(lab, reg) or lab) == gold[d] if lab else False

        base_ok += ok(base)
        final = picked if accepted else base
        kept_ok += ok(final)
        if accepted and row["rule"] == "verify":
            if ok(picked):
                only_guard_ok += 0
            elif ok(base):
                rejected.append((d, base, picked, why))
    print(f"vol{vol} {tag}: n={n}")
    print(f"  只有 base        : {base_ok}/{n} = {100*base_ok/n:.1f}%")
    print(f"  base + 守卫后    : {kept_ok}/{n} = {100*kept_ok/n:.1f}%")
    if rejected:
        print(f"  守卫本该拦下的错误改动 {len(rejected)} 条：")
        for d, base, picked, why in rejected[:10]:
            print(f"    D{d} {base} → {picked}  [{why}]")


if __name__ == "__main__":
    main()
