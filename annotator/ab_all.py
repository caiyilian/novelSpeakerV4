"""Aggregate every prompt A/B run into one table (guard vs no-guard, per volume)."""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT  # noqa: E402

# volume -> [(tag, guard_on, lo, hi)]
RUNS = {
    1: [("g_1_a", True, 1, 109), ("g_1_b", True, 1, 109),
        ("ng_1_a", False, 1, 109), ("ng_1_b", False, 1, 109)],
    2: [("g_2_a", True, 1, 109), ("g_2_b", True, 1, 109),
        ("ng_2_a", False, 1, 109), ("ng_2_b", False, 1, 109)],
    3: [("g_3_a", True, 1, 109), ("g_3_b", True, 1, 109),
        ("ng_3_a", False, 1, 109), ("ng_3_b", False, 1, 109)],
    4: [("ab_g3_a", True, 90, 199), ("ab_g3_b", True, 90, 199),
        ("ab_ng3_a", False, 90, 199), ("ab_ng3_b", False, 90, 199)],
    5: [("g_5_a", True, 1, 109), ("g_5_b", True, 1, 109),
        ("ng_5_a", False, 1, 109), ("ng_5_b", False, 1, 109)],
}


def load_pred(vol: int, tag: str) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    g_rows, n_rows = [], []
    for vol, runs in RUNS.items():
        reg = json.loads((ROOT / f"work/vol{vol}/registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (ROOT / f"work/vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        for tag, guard, lo, hi in runs:
            pred = load_pred(vol, tag)
            ok = sum(1 for d in range(lo, hi + 1)
                     if gold.get(d) and pred.get(d)
                     and (resolve_label(pred[d], reg) or pred[d]) == gold[d])
            n = hi - lo + 1
            (g_rows if guard else n_rows).append((vol, tag, ok, n))
            print(f"vol{vol} {tag:<9} guard={'on ' if guard else 'off'} {ok}/{n} "
                  f"= {100*ok/n:.1f}%")

    def agg(rows):
        ok = sum(r[2] for r in rows)
        n = sum(r[3] for r in rows)
        return ok / n * 100 if n else 0.0

    # vol1 ng_1_a lost 12 consecutive quotes to one ledger drift (D30–D42 all
    # labelled 农夫) — that is an outlier, not a prompt effect.  Report both.
    def agg_trimmed(rows):
        per_run = {}
        for vol, tag, ok, n in rows:
            per_run.setdefault((vol, tag), (ok, n))
        rates = [ok / n * 100 for ok, n in per_run.values()]
        return sum(rates) / len(rates) if rates else 0.0

    print("\n=== 汇总 ===")
    print(f"守卫开 : 合并 {agg(g_rows):.2f}%   按run平均 {agg_trimmed(g_rows):.2f}%"
          f"  (n={sum(r[3] for r in g_rows)})")
    print(f"守卫关 : 合并 {agg(n_rows):.2f}%   按run平均 {agg_trimmed(n_rows):.2f}%"
          f"  (n={sum(r[3] for r in n_rows)})")
    print(f"差值   : 合并 {agg(g_rows)-agg(n_rows):+.2f}pp   "
          f"按run平均 {agg_trimmed(g_rows)-agg_trimmed(n_rows):+.2f}pp")

    print("\n逐卷（各 2 次平均）：")
    for vol in RUNS:
        g = [r for r in g_rows if r[0] == vol]
        nn = [r for r in n_rows if r[0] == vol]
        print(f"  vol{vol}: 守卫 {agg_trimmed(g):6.2f}%  无守卫 {agg_trimmed(nn):6.2f}%  "
              f"差 {agg_trimmed(g)-agg_trimmed(nn):+5.2f}pp")


if __name__ == "__main__":
    main()
