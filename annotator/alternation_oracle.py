"""Would an oracle alternation repair help? Upper bound for the structure pass.

For every dialogue run, compare the base labels with the *gold* labels and ask:
  * how many adjacent pairs does gold alternate?
  * how many does the base alternate?
If gold itself is not alternating in a run, then "force alternation" is simply
the wrong model and the whole idea must be dropped.
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines, ROOT  # noqa: E402
sys.path.insert(0, str(ANN))
import alternation_pass as ap  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    tot = {"runs": 0, "gold_alt": 0, "base_alt": 0, "both": 0}
    for v in range(1, 6):
        lines = read_lines(ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = build_records(v)
        gold = {}
        for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        base = {}
        for line in (ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt").read_text(
                encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    base[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        runs = [r for r in ap.build_runs(lines, recs) if len(r) >= 4]
        g_alt = b_alt = both = 0
        for run in runs:
            gl = [gold.get(d, "") for d in run]
            bl = [base.get(d, "") for d in run]
            if any(not x for x in gl + bl) or "无人称引语" in gl:
                continue
            tot["runs"] += 1
            ga = ap.alternation(gl) == len(gl) - 1
            tot["gold_alt"] += ga
            ba = ap.alternation(bl) == len(bl) - 1
            tot["base_alt"] += ba
            g_alt += ga
            b_alt += ba
            both += ga and ba
        print(f"vol{v}: 可比较 run={tot['runs']}  gold 严格交替={g_alt}  "
              f"base 严格交替={b_alt}  两者都对={both}")
    print(f"\n合计：run={tot['runs']}  gold 交替={tot['gold_alt']}  base 交替={tot['base_alt']}")


if __name__ == "__main__":
    main()
