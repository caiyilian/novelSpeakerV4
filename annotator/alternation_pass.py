# -*- coding: utf-8 -*-
"""Alternation-constrained speaker assignment (structure pass).

Motivation
----------
The biggest remaining error class is person->person (166 cases in 7009, 2.37%),
dominated by 罗伦斯<->赫萝 swaps inside long dialogue exchanges.  Candidate
verification failed because it looks at a 2-3 line window, where "speaker" and
"the person being described" are indistinguishable.

This pass uses the one signal that *is* reliable over an exchange: **turns
alternate**.  Inside a dialogue run with no narration between turns, the same
speaker does not speak twice in a row unless the text says so.

Method
------
1. Split each volume into *runs*: maximal stretches of consecutive quote lines
   with no intervening narration line.
2. For a run, collect the base labels.  If exactly two distinct labels appear,
   the run is a candidate for alternation repair.
3. Alternation score = number of adjacent pairs whose label differs.
   A strict alternation (score = len-1) is *confirmed* and left alone.
   Runs below that are "broken"; we try rebuilding them as ABAB… from the
   majority-consistent alignment that maximises agreement with the base labels.
4. Only accept the rebuild when it strictly increases the alternation score AND
   keeps at least ceil(len*0.6) of the original labels (so we cannot invent a
   wholesale new assignment).

Everything is deterministic — no model calls.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = ROOT / "work"


def _line_of(recs: list[dict]) -> dict[int, int]:
    return {r["d"]: r["line"] for r in recs}


def build_runs(lines: list[str], recs: list[dict], max_narration: int = 2) -> list[list[int]]:
    """Quotes separated by at most `max_narration` narration lines belong together.

    Most turns in this corpus are separated by a single narration line
    ("XX 说道。"), so the strict "adjacent" rule would make every run length 1.
    A gap of one or two narration lines still means "same exchange".
    """
    by_line = _line_of(recs)
    runs: list[list[int]] = []
    cur: list[int] = []
    prev_line = None
    for r in recs:
        ln = r["line"]
        if cur and prev_line is not None:
            gap = ln - prev_line - 1
            # count only lines that carry no quote
            narration = 0
            for k in range(prev_line + 1, ln):
                if "「" not in lines[k - 1]:
                    narration += 1
            if narration > max_narration or ln == prev_line:
                if ln != prev_line:
                    runs.append(cur)
                    cur = []
        cur.append(r["d"])
        prev_line = max(prev_line or ln, ln)
    if cur:
        runs.append(cur)
    return runs


def alternation(labels: list[str]) -> int:
    return sum(1 for a, b in zip(labels, labels[1:]) if a != b)


def rebuild(labels: list[str]) -> list[str] | None:
    """Try both ABAB phases and pick the better; None if nothing improves."""
    counts = Counter(labels)
    if len(counts) != 2:
        return None
    a, b = [x for x, _ in counts.most_common(2)]
    n = len(labels)
    if n < 4:
        return None
    best, best_agree = None, -1
    for phase in (0, 1):
        cand = [(a if (i + phase) % 2 == 0 else b) for i in range(n)]
        agree = sum(1 for x, y in zip(cand, labels) if x == y)
        if agree > best_agree:
            best, best_agree = cand, agree
    assert best is not None
    if alternation(best) <= alternation(labels):
        return None
    # alignment may only start from a high-agreement phase; require that the
    # flipped positions are always the minority of the run, else the base is
    # probably right and the "run" is not really alternating.
    if best_agree < 0.6 * n:
        return None
    return best


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    vols = [int(x) for x in sys.argv[2:]] or [1, 2, 3, 4, 5]
    total_changed = 0
    for v in vols:
        lines = read_lines(ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = build_records(v)
        reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        base = {}
        path = ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt"
        if not path.exists():
            print(f"vol{v}: missing {path}")
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    base[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass

        runs = build_runs(lines, recs)
        out = dict(base)
        changed = []
        for run in runs:
            labels = [base.get(d, "") for d in run]
            if any(not x for x in labels):
                continue
            if "无人称引语" in labels:
                continue
            fixed = rebuild(labels)
            if not fixed:
                continue
            for d, new in zip(run, fixed):
                if new != base.get(d):
                    out[d] = new
                    changed.append((d, base.get(d), new, len(run)))

        dst = ANN / "results" / f"baseline_vol{v}_{tag}_alt"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "raw_output.txt").write_text(
            "\n".join(f"D{r['d']:04d}|{out.get(r['d'], '')}" for r in recs) + "\n",
            encoding="utf-8")
        (dst / "alt_log.json").write_text(
            json.dumps([{"d": d, "old": o, "new": n, "run_len": L} for d, o, n, L in changed],
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"vol{v}: runs={len(runs)} changed={len(changed)}")
        total_changed += len(changed)
    print(f"total changed: {total_changed}")


if __name__ == "__main__":
    main()
