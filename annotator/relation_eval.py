# -*- coding: utf-8 -*-
"""Offline evaluation of the narrative-only cast-relation graph.

Everything in `relations.py` is built without touching a label.  This file is
the only place that reads gold, and only to score.

Three measurements
------------------
  cue       Coverage / precision of the *directly stated* attributions
            ("the narration says X spoke").  This is the layer a downstream
            caller may trust blindly.
  scene     Does the relation graph recover the set of speakers of a scene?
            P/R/F1 + exact-set rate.  This is the graph's information ceiling.
  coverage  For quotes where the narration says nothing: is the truth at least
            inside the candidate set (K = 3/5/8)?  Measured three ways:
              window  : characters mentioned in a ±k line narration window
              scene   : characters mentioned anywhere in the scene
              graph   : scene participants ranked by relation weight + mention
            Plus "on baseline errors": among the quotes the current best
            annotator gets wrong, how often is the truth in the set at all?

Usage
-----
    python annotator/relation_eval.py
    python annotator/relation_eval.py --name-source canonical --volumes 4 5
    python annotator/relation_eval.py --out work/relation_eval.json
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


# ─────────────────────────── scoring helpers ───────────────────────────


def _prf(pred: set[str], truth: set[str]) -> tuple[int, int, int]:
    return len(pred & truth), len(pred - truth), len(truth - pred)


def eval_direct(graph: R.Graph, gold: dict[int, str]) -> dict:
    """How good is the layer that says "the narration states X spoke"?"""
    per_source: dict[str, dict] = defaultdict(lambda: {"n": 0, "hit": 0, "scored": 0})
    wrong: list[dict] = []
    for d, lab in graph.labels.items():
        if not lab.direct:
            continue
        truth = gold.get(d, "")
        row = per_source[lab.source]
        row["n"] += 1
        if lab.speaker == truth:
            row["hit"] += 1
        elif is_scored(truth) and len(wrong) < 15:
            wrong.append({"d": d, "line": lab.line, "source": lab.source,
                          "pred": lab.speaker, "gold": truth, "note": lab.note})
        if is_scored(truth):
            row["scored"] += 1
    scored_d = [d for d, s in gold.items() if is_scored(s)]
    direct_hit = sum(1 for d, lab in graph.labels.items()
                     if lab.direct and lab.speaker == gold.get(d))
    direct_n = sum(1 for d, lab in graph.labels.items() if lab.direct)
    covered = [d for d in scored_d if d in graph.labels and graph.labels[d].direct]
    return {
        "by_source": {k: {**v, "pct": round(100 * v["hit"] / max(1, v["n"]), 2)}
                      for k, v in per_source.items()},
        "direct_quotes": direct_n,
        "direct_correct": direct_hit,
        "direct_precision_pct": round(100 * direct_hit / max(1, direct_n), 2),
        "scored_quotes": len(scored_d),
        "direct_scored_coverage_pct": round(100 * len(covered) / max(1, len(scored_d)), 2),
        "wrong_examples": wrong,
    }


def eval_queue(graph: R.Graph, gold: dict[int, str]) -> dict:
    rows = [(d, lab) for d, lab in graph.labels.items() if lab.source == "queue"]
    hit = sum(1 for d, lab in rows if lab.speaker == gold.get(d))
    return {
        "queue_quotes": len(rows),
        "queue_correct": hit,
        "queue_precision_pct": round(100 * hit / max(1, len(rows)), 2),
    }


def eval_overall(graph: R.Graph, gold: dict[int, str], baseline: dict[int, str]) -> dict:
    scored = [d for d, s in gold.items() if is_scored(s)]
    pred = {d: lab.speaker for d, lab in graph.labels.items()}
    hit = sum(1 for d in scored if pred.get(d) == gold[d])
    covered = sum(1 for d in scored if d in pred)
    base_scored = [d for d in scored if d in baseline]
    base_hit = sum(1 for d in base_scored if baseline[d] == gold[d])
    # "structural" score: treat 无人称 as out of scope for the graph
    return {
        "scored_quotes": len(scored),
        "graph_covered": covered,
        "graph_coverage_pct": round(100 * covered / max(1, len(scored)), 2),
        "graph_accuracy_pct": round(100 * hit / max(1, len(scored)), 2),
        "graph_accuracy_on_covered_pct": round(100 * hit / max(1, covered), 2),
        "baseline_accuracy_pct": round(100 * base_hit / max(1, len(base_scored)), 2),
        "baseline_quotes": len(base_scored),
    }


def eval_scene(graph: R.Graph, gold: dict[int, str]) -> dict:
    """P/R of recovering the set of speaking characters per scene.

    Reported twice: `all` (everything mentioned in the scene) and `core`
    (characters with >= 2 mentions or a direct cue) — the latter is the set that
    should be handed to an annotator as candidate constraints.
    """
    tp = fp = fn = 0
    ctp = cfp = cfn = 0
    exact = core_exact = 0
    rows = []
    for scene in graph.scenes:
        pred = {p for p in scene["participants"] if p and p not in NULL_SPEAKER}
        core = {
            p for p, n in scene.get("mention_counts", {}).items()
            if p in pred and n >= 2
        }
        truth = {gold[d] for d in range(scene["d_start"], scene["d_end"] + 1)
                 if is_scored(gold.get(d, ""))}
        if not truth:
            continue
        a, b, c = _prf(pred, truth)
        tp += a
        fp += b
        fn += c
        a2, b2, c2 = _prf(core, truth)
        ctp += a2
        cfp += b2
        cfn += c2
        exact += int(pred == truth)
        core_exact += int(core == truth)
        if len(rows) < 6:
            rows.append({"scene_id": scene["scene_id"], "pred": sorted(pred),
                         "core": sorted(core), "truth": sorted(truth)})
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    cp = ctp / max(1, ctp + cfp)
    cr = ctp / max(1, ctp + cfn)
    return {
        "scenes": len(graph.scenes),
        "all": {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / max(1e-9, p + r), 4),
                "exact_pct": round(100 * exact / max(1, len(graph.scenes)), 2)},
        "core": {"precision": round(cp, 4), "recall": round(cr, 4),
                 "f1": round(2 * cp * cr / max(1e-9, cp + cr), 4),
                 "exact_pct": round(100 * core_exact / max(1, len(graph.scenes)), 2)},
        "avg_pred_size": round(tp / max(1, len(graph.scenes)) + fp / max(1, len(graph.scenes)), 2),
        "avg_truth_size": round(tp / max(1, len(graph.scenes)) + fn / max(1, len(graph.scenes)), 2),
        "examples": rows,
    }


def candidate_sets(graph: R.Graph, lines: list[str], table: R.AliasTable) -> dict[str, dict[int, list[str]]]:
    """Three candidate orderings per quote, all text-derived."""
    by_line_quotes = defaultdict(list)
    for rec in graph.recs:
        by_line_quotes[rec["line"]].append(rec)

    scene_of: dict[int, dict] = {}
    for scene in graph.scenes:
        for d in range(scene["d_start"], scene["d_end"] + 1):
            scene_of[d] = scene

    def window(rec: dict, before: int = 3, after: int = 2) -> list[str]:
        order: list[str] = []
        for step in range(1, before + 1):
            probe = rec["line"] - step
            if probe < 1:
                break
            if step > 1 and by_line_quotes.get(probe):
                break
            for _, _, label, _ in table.find(lines[probe - 1]):
                if label not in order:
                    order.append(label)
        for step in range(1, after + 1):
            probe = rec["line"] + step
            if probe > len(lines):
                break
            if step > 1 and by_line_quotes.get(probe):
                break
            for _, _, label, _ in table.find(lines[probe - 1]):
                if label not in order:
                    order.append(label)
        return order

    out: dict[str, dict[int, list[str]]] = {"window": {}, "scene": {}, "graph": {}}
    for rec in graph.recs:
        d = rec["d"]
        win = window(rec)
        out["window"][d] = win
        scene = scene_of.get(d)
        parts = [p for p in (scene["participants"] if scene else []) if p]
        out["scene"][d] = parts
        # graph order: in-window first (recency), then by *local* mention count,
        # then by relation weight.  Local counts beat global co-occurrence: the
        # protagonist pair is globally strongest but often absent from a scene.
        counts = (scene or {}).get("mention_counts", {})
        weighted = []
        for idx, name in enumerate(parts):
            local = counts.get(name, 0)
            partner = 0.0
            for other in win[:1]:
                partner = max(partner, graph.relations.get(other, {}).get(name, 0.0))
            weighted.append((name, (0 if name in win else 1), -local, -partner, idx))
        weighted.sort(key=lambda x: x[1:])
        out["graph"][d] = [w[0] for w in weighted]
    return out


def eval_coverage(
    graph: R.Graph,
    cands: dict[str, dict[int, list[str]]],
    gold: dict[int, str],
    baseline: dict[int, str],
    ks=(3, 5, 8),
) -> dict:
    scored = [d for d, s in gold.items() if is_scored(s)]
    result: dict = {"volume_characters": len(graph["characters"]) if isinstance(graph, dict)
                    else len(graph.characters), "scored_quotes": len(scored)}
    for mode, per_d in cands.items():
        rows = {}
        for k in ks:
            hit = sum(1 for d in scored if gold[d] in per_d.get(d, [])[:k])
            rows[str(k)] = {"hit": hit, "n": len(scored), "pct": round(100 * hit / max(1, len(scored)), 2)}
        rows["all"] = {
            "hit": sum(1 for d in scored if gold[d] in per_d.get(d, [])),
            "n": len(scored),
            "pct": round(100 * sum(1 for d in scored if gold[d] in per_d.get(d, [])) / max(1, len(scored)), 2),
        }
        result[mode] = rows
    # headroom on the quotes the baseline gets wrong
    errs = [d for d in scored if d in baseline and baseline[d] != gold[d]]
    head = {}
    for mode, per_d in cands.items():
        head[mode] = {
            str(k): {
                "hit": sum(1 for d in errs if gold[d] in per_d.get(d, [])[:k]),
                "n": len(errs),
                "pct": round(100 * sum(1 for d in errs if gold[d] in per_d.get(d, [])[:k]) / max(1, len(errs)), 2),
            }
            for k in ks
        }
    result["on_baseline_errors"] = head
    result["baseline_error_quotes"] = len(errs)
    result["avg_window_size"] = round(
        sum(len(v) for v in cands["window"].values()) / max(1, len(cands["window"])), 2)
    return result


# ─────────────────────────── driver ───────────────────────────


def run(volumes: list[int], name_source: str, tag: str) -> dict:
    report: dict = {"name_source": name_source, "volumes": {}}
    agg_cov: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"hit": 0, "n": 0})
    )
    agg_head: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"hit": 0, "n": 0})
    )
    agg_src = defaultdict(lambda: {"n": 0, "hit": 0})
    for v in volumes:
        graph = R.build(v, name_source=name_source)
        lines = R.read_novel(v)
        table = R.load_aliases(v, name_source)
        gold = load_gold(v)
        baseline = load_baseline(v, tag)

        direct = eval_direct(graph, gold)
        queue = eval_queue(graph, gold)
        overall = eval_overall(graph, gold, baseline)
        scene = eval_scene(graph, gold)
        cands = candidate_sets(graph, lines, table)
        coverage = eval_coverage(graph, cands, gold, baseline)

        report["volumes"][v] = {
            "graph": {
                "characters": len(graph.characters),
                "scenes": len(graph.scenes),
                "source_stats": dict(graph.source_stats),
                "cue_stats": dict(graph.cue_stats),
                "top_relations": {
                    a: list(b.items())[:5] for a, b in list(graph.relations.items())[:8]
                },
            },
            "direct": direct,
            "queue": queue,
            "overall": overall,
            "scene": scene,
            "coverage": coverage,
        }
        for mode, rows in coverage.items():
            if not isinstance(rows, dict) or mode == "on_baseline_errors":
                continue
            for k, row in rows.items():
                if isinstance(row, dict) and "hit" in row:
                    agg_cov[mode][k]["hit"] += row["hit"]
                    agg_cov[mode][k]["n"] += row["n"]
        for mode, rows in coverage["on_baseline_errors"].items():
            for k, row in rows.items():
                agg_head[mode][k]["hit"] += row["hit"]
                agg_head[mode][k]["n"] += row["n"]
        for sig, row in direct["by_source"].items():
            agg_src[sig]["n"] += row["n"]
            agg_src[sig]["hit"] += row["hit"]
        print(
            f"vol{v}: direct cov={direct['direct_scored_coverage_pct']}% "
            f"P={direct['direct_precision_pct']}% | graph acc={overall['graph_accuracy_pct']}% "
            f"(base {overall['baseline_accuracy_pct']}%) | sceneF1={scene['core']['f1']} "
            f"| cov@3/5/8 scene={coverage['scene']['3']['pct']}/{coverage['scene']['5']['pct']}/"
            f"{coverage['scene']['8']['pct']} graph={coverage['graph']['3']['pct']}/"
            f"{coverage['graph']['5']['pct']}/{coverage['graph']['8']['pct']} "
            f"err@5={coverage['on_baseline_errors']['graph']['5']['pct']}%",
            flush=True,
        )

    def pct(row: dict) -> float:
        return round(100 * row["hit"] / max(1, row["n"]), 2)

    report["aggregate"] = {
        "coverage": {m: {k: {"hit": v["hit"], "n": v["n"], "pct": pct(v)} for k, v in rows.items()}
                     for m, rows in agg_cov.items()},
        "on_baseline_errors": {m: {k: {"hit": v["hit"], "n": v["n"], "pct": pct(v)} for k, v in rows.items()}
                               for m, rows in agg_head.items()},
        "direct_precision": {s: {"n": v["n"], "hit": v["hit"], "pct": pct(v)} for s, v in agg_src.items()},
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--name-source", default="registry", choices=list(R.NAME_SOURCES))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    report = run(args.volumes, args.name_source, args.tag)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nwrote {out}")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
