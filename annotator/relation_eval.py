# -*- coding: utf-8 -*-
"""Offline evaluation of the narrative-only cast-relation graph.

Three measurements, each answerable without labels for *construction*:

  Step 1  Cue coverage / precision
          How often does the narration actually say who spoke?  Precision is
          measured against gold *only at evaluation time*.

  Step 1b Scene-participant prediction
          Given a scene, does the relation graph recover the set of characters
          who actually speak in it?  P/R against the gold speaker set.
          This is the graph's information ceiling.

  Step 2  Candidate-set coverage
          For each quote, order the characters found in a ±k line narration
          window (recency-ordered) and ask whether the gold speaker is inside
          the top-K.  K=3/5/8 plus the "whole volume" baseline.
          This is the hard ceiling of "A only has to discriminate".

Usage
-----
    python annotator/relation_eval.py                  # vol 1-5, registry source
    python annotator/relation_eval.py --name-source canonical
    python annotator/relation_eval.py --volumes 3 4 5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANN = Path(__file__).resolve().parent
ROOT = ANN.parent
if str(ANN) not in sys.path:
    sys.path.insert(0, str(ANN))

import relations as R  # noqa: E402

WORK = ROOT / "work"
NULL_SPEAKER = R.NULL_SPEAKER
NARRATION = R.NARRATION


# ─────────────────────────── gold (evaluation only) ───────────────────────────


def load_gold(volume: int) -> dict[int, str]:
    """d -> final speaker.  ONLY called from the evaluation side."""
    path = WORK / f"vol{volume}" / "final_decisions.jsonl"
    out: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        d = int(row.get("d", 0))
        out[d] = str(row.get("final") or row.get("v1_canon") or "").strip()
    return out


def load_baseline(volume: int, tag: str = "final") -> dict[int, str]:
    """Current best annotator output (for the "discrimination headroom" table)."""
    path = ANN / "results" / f"baseline_vol{volume}_{tag}" / "raw_output.txt"
    if not path.exists():
        return {}
    out: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        left, right = line.split("|", 1)
        try:
            out[int(left.lstrip("D"))] = right.strip()
        except ValueError:
            continue
    return out


def is_scored(label: str) -> bool:
    return bool(label) and label not in NULL_SPEAKER and label != NARRATION


# ─────────────────────────── step 1 ───────────────────────────


def eval_cues(graph: dict, gold: dict[int, str]) -> dict:
    """Precision / coverage of the narration cues as direct speaker evidence."""
    cues = graph["cues"]
    per_signal: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "hit": 0})
    answered: set[int] = set()
    hit_total = 0
    n_total = 0
    wrong_examples: list[dict] = []
    for cue in cues:
        if not cue["char"] or cue.get("role") == "addressee":
            continue
        sig = cue["signal"]
        truth = gold.get(cue["d"], "")
        per_signal[sig]["n"] += 1
        if cue["char"] == truth:
            per_signal[sig]["hit"] += 1
            hit_total += 1
        elif len(wrong_examples) < 12 and is_scored(truth):
            wrong_examples.append({"d": cue["d"], "signal": sig, "pred": cue["char"], "gold": truth})
        if is_scored(truth):
            n_total += 1
        answered.add(cue["d"])
    scored_d = [d for d, s in gold.items() if is_scored(s)]
    for sig, row in per_signal.items():
        row["pct"] = round(100 * row["hit"] / max(1, row["n"]), 2)
    return {
        "signals": dict(per_signal),
        "cued_quotes": len(answered),
        "quotes": len(gold),
        "scored_quotes": len(scored_d),
        "cue_coverage_pct": round(100 * len(answered) / max(1, len(gold)), 2),
        "precision_pct": round(100 * hit_total / max(1, n_total), 2),
        "wrong_examples": wrong_examples,
    }


# ─────────────────────────── step 1b ───────────────────────────


def eval_scene_participants(graph: dict, gold: dict[int, str]) -> dict:
    """P/R of recovering the set of speaking characters per scene."""
    tp = fp = fn = 0
    exact = 0
    scene_rows = []
    for scene in graph["scenes"]:
        pred = {p for p in scene["participants"] if p and p not in NULL_SPEAKER}
        truth = {
            gold[d]
            for d in range(scene["d_start"], scene["d_end"] + 1)
            if is_scored(gold.get(d, ""))
        }
        if not truth:
            continue
        tp += len(pred & truth)
        fp += len(pred - truth)
        fn += len(truth - pred)
        exact += int(pred == truth)
        scene_rows.append(
            {
                "scene_id": scene["scene_id"],
                "pred": sorted(pred),
                "truth": sorted(truth),
                "exact": pred == truth,
            }
        )
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "scenes": len(scene_rows),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "exact_scenes": exact,
        "exact_pct": round(100 * exact / max(1, len(scene_rows)), 2),
        "examples": scene_rows[:8],
    }


# ─────────────────────────── step 2 ───────────────────────────


def eval_candidate_coverage(
    graph: dict,
    recs: list[dict],
    gold: dict[int, str],
    lines: list[str],
    table: R.AliasTable,
    *,
    baseline: dict[int, str] | None = None,
    ks=(3, 5, 8),
) -> dict:
    """Top-K coverage of the gold speaker inside a recency-ordered window."""
    mentions = R.mention_spans(lines, table)
    bodies = R.body_cues(lines, table)
    windows = R.nearby_candidates(recs, lines, mentions, bodies)
    n_volume = len([c for c in graph["characters"]])

    stats = {k: {"n": 0, "hit": 0} for k in ks}
    stats["all"] = {"n": 0, "hit": 0}
    rank_hist: Counter[int] = Counter()
    no_window = 0

    # Scene-prior variant: restrict to the scene's participants, recency order
    scene_of: dict[int, dict] = {}
    for scene in graph["scenes"]:
        for d in range(scene["d_start"], scene["d_end"] + 1):
            scene_of[d] = scene
    scene_stats = {k: {"n": 0, "hit": 0} for k in ks}

    # Baseline-corrected headroom: on quotes the current annotator gets wrong,
    # how often is the truth inside the candidate set at all?
    err_stats = {k: {"n": 0, "hit": 0} for k in ks}

    for rec in recs:
        d = rec["d"]
        truth = gold.get(d, "")
        if not is_scored(truth):
            continue
        ordered = R.ordered_candidates(windows[d])
        if not ordered:
            no_window += 1
        if truth in ordered:
            rank_hist[ordered.index(truth) + 1] += 1
        for k in list(ks) + ["all"]:
            stats[k]["n"] += 1
            if k == "all":
                ok = truth in ordered
            else:
                ok = truth in ordered[:k]
            if ok:
                stats[k]["hit"] += 1
        scene = scene_of.get(d)
        if scene:
            scene_order = [p for p in scene["participants"] if p]
            scene_order.sort(key=lambda p: (0 if p in windows[d].before else 1, ordered.index(p) if p in ordered else 99))
            for k in ks:
                scene_stats[k]["n"] += 1
                if truth in scene_order[:k]:
                    scene_stats[k]["hit"] += 1
        if baseline:
            pred = baseline.get(d, "")
            if pred != truth:
                for k in ks:
                    err_stats[k]["n"] += 1
                    if truth in ordered[:k]:
                        err_stats[k]["hit"] += 1

    def pct(row: dict) -> float:
        return round(100 * row["hit"] / max(1, row["n"]), 2)

    return {
        "volume_characters": n_volume,
        "scored_quotes": stats[ks[0]]["n"],
        "empty_window": no_window,
        "coverage": {str(k): {"n": stats[k]["n"], "hit": stats[k]["hit"], "pct": pct(stats[k])}
                     for k in list(ks) + ["all"]},
        "scene_restricted": {str(k): {"n": scene_stats[k]["n"], "hit": scene_stats[k]["hit"],
                                      "pct": pct(scene_stats[k])} for k in ks},
        "on_baseline_errors": {str(k): {"n": err_stats[k]["n"], "hit": err_stats[k]["hit"],
                                        "pct": pct(err_stats[k])} for k in ks},
        "rank_histogram": dict(sorted(rank_hist.items())[:10]),
        "avg_window_size": round(
            sum(len(R.ordered_candidates(windows[r["d"]])) for r in recs) / max(1, len(recs)), 2),
    }


# ─────────────────────────── driver ───────────────────────────


def run(volumes: list[int], name_source: str, before: int, after: int, tag: str) -> dict:
    report: dict = {"name_source": name_source, "window": [before, after], "volumes": {}}
    agg = {"cov": defaultdict(lambda: {"n": 0, "hit": 0}),
           "scene": defaultdict(lambda: {"n": 0, "hit": 0}),
           "err": defaultdict(lambda: {"n": 0, "hit": 0}),
           "cues": Counter(), "cue_hit": Counter(), "cue_n": Counter()}
    for v in volumes:
        graph = R.build_relation_graph(
            v, name_source=name_source, before_lines=before, after_lines=after
        )
        # graph primitives recomputed here so evaluation stays a pure consumer
        lines = (ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt")
                 ).read_text(encoding="utf-8-sig").splitlines()
        table = R.load_aliases(v, name_source)
        recs = R.quote_occurrences(lines)
        gold = load_gold(v)
        baseline = load_baseline(v, tag)

        cue_eval = eval_cues(graph, gold)
        scene_eval = eval_scene_participants(graph, gold)
        cov_eval = eval_candidate_coverage(
            graph, recs, gold, lines, table, baseline=baseline
        )
        report["volumes"][v] = {
            "graph": {
                "characters": len(graph["characters"]),
                "scenes": len(graph["scenes"]),
                "cue_stats": graph["cue_stats"],
                "top_relations": {
                    a: list(b.items())[:5] for a, b in list(graph["relations"].items())[:6]
                },
            },
            "cue": cue_eval,
            "scene_participants": scene_eval,
            "coverage": cov_eval,
        }
        for k, row in cov_eval["coverage"].items():
            agg["cov"][k]["n"] += row["n"]
            agg["cov"][k]["hit"] += row["hit"]
        for k, row in cov_eval["scene_restricted"].items():
            agg["scene"][k]["n"] += row["n"]
            agg["scene"][k]["hit"] += row["hit"]
        for k, row in cov_eval["on_baseline_errors"].items():
            agg["err"][k]["n"] += row["n"]
            agg["err"][k]["hit"] += row["hit"]
        for sig, row in cue_eval["signals"].items():
            agg["cue_n"][sig] += row["n"]
            agg["cue_hit"][sig] += row["hit"]
        print(
            f"vol{v}: cues={graph['cue_stats']} cueP={cue_eval['precision_pct']}% "
            f"sceneF1={scene_eval['f1']} cov@3={cov_eval['coverage']['3']['pct']}% "
            f"cov@5={cov_eval['coverage']['5']['pct']}% cov@8={cov_eval['coverage']['8']['pct']}%",
            flush=True,
        )

    def _pct(row: dict) -> float:
        return round(100 * row["hit"] / max(1, row["n"]), 2)

    report["aggregate"] = {
        "coverage": {k: {"n": v["n"], "hit": v["hit"], "pct": _pct(v)} for k, v in agg["cov"].items()},
        "scene_restricted": {k: {"n": v["n"], "hit": v["hit"], "pct": _pct(v)} for k, v in agg["scene"].items()},
        "on_baseline_errors": {k: {"n": v["n"], "hit": v["hit"], "pct": _pct(v)} for k, v in agg["err"].items()},
        "cue_precision": {
            sig: {"n": agg["cue_n"][sig], "hit": agg["cue_hit"][sig],
                  "pct": round(100 * agg["cue_hit"][sig] / max(1, agg["cue_n"][sig]), 2)}
            for sig in sorted(agg["cue_n"])
        },
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--name-source", default="registry", choices=list(R.NAME_SOURCES))
    ap.add_argument("--before", type=int, default=3)
    ap.add_argument("--after", type=int, default=2)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    report = run(args.volumes, args.name_source, args.before, args.after, args.tag)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\nwrote {out}")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
