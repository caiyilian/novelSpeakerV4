"""Dataset helpers: align novel quotes with answer labels, build scenes."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.scene_sequence import build_scene_segments  # noqa: E402

QUOTE_RE = re.compile(r"「[^」]*」")
MARK_RE = re.compile(r"【([^】]+)】")


def volume_dir(volume: int) -> Path:
    return ROOT / "data" if volume == 1 else ROOT / "data" / f"volume{volume}"


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def quote_occurrences(lines: list[str]) -> list[dict]:
    out = []
    for ln, line in enumerate(lines, 1):
        seen = 0
        for m in QUOTE_RE.finditer(line):
            seen += 1
            out.append({"line": ln, "quote": m.group(0), "ord_in_line": seen})
    return out


def answer_labels(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    return [m.group(1).strip() for m in MARK_RE.finditer(text)]


def build_records(volume: int) -> list[dict]:
    vdir = volume_dir(volume)
    lines = read_lines(vdir / "novel.txt")
    occ = quote_occurrences(lines)
    labels = answer_labels(vdir / "answers.txt")
    if len(occ) != len(labels):
        raise SystemExit(
            f"vol{volume}: quotes={len(occ)} answers={len(labels)} — alignment broken"
        )
    recs = []
    for i, (q, lab) in enumerate(zip(occ, labels), 1):
        recs.append({
            "d": i,
            "line": q["line"],
            "ord": q["ord_in_line"],
            "quote": q["quote"],
            "v1": lab,
        })
    return recs


def build_scenes(lines: list[str], recs: list[dict], max_turns: int = 40) -> list[dict]:
    dialogue_list = [(r["line"], r["quote"]) for r in recs]
    segs = build_scene_segments(lines, dialogue_list, max_turns=max_turns)
    out = []
    for s in segs:
        out.append({
            "scene_id": s["scene_id"],
            "d_start": s["start_index"] + 1,
            "d_end": s["end_index"],
            "raw_start": s["raw_start"],
            "raw_end": s["raw_end"],
        })
    return out


def scene_of(scenes: list[dict]) -> dict[int, int]:
    mapping = {}
    for idx, s in enumerate(scenes):
        for d in range(s["d_start"], s["d_end"] + 1):
            mapping[d] = idx
    return mapping


def render_scene(
    lines: list[str],
    recs: list[dict],
    seg: dict,
    pad: int = 20,
    mark: bool = True,
) -> tuple[str, list[int]]:
    """Render a scene with [D#] markers on the quotes that belong to it."""
    lo = max(1, seg["raw_start"] - pad)
    hi = min(len(lines), seg["raw_end"] + pad)
    ids_by_line: dict[int, list[int]] = {}
    for r in recs:
        if seg["d_start"] <= r["d"] <= seg["d_end"]:
            ids_by_line.setdefault(r["line"], []).append(r["d"])

    rendered = []
    for ln in range(lo, hi + 1):
        text = lines[ln - 1]
        ids = ids_by_line.get(ln, [])
        if mark and ids:
            counter = {"i": 0}

            def repl(m, counter=counter, ids=ids):
                if counter["i"] < len(ids):
                    tag = f"[D{ids[counter['i']]}]"
                    counter["i"] += 1
                    return tag + m.group(0)
                return m.group(0)

            text = QUOTE_RE.sub(repl, text)
        rendered.append(f"L{ln}: {text}")
    return "\n".join(rendered), list(range(seg["d_start"], seg["d_end"] + 1))


def label_vocabulary(recs: list[dict]) -> dict[str, int]:
    from collections import Counter
    c = Counter()
    for r in recs:
        for p in r["v1"].split("|"):
            p = p.strip()
            if p:
                c[p] += 1
    return dict(c.most_common())
