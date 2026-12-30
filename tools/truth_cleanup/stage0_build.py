"""Stage 0: build per-volume quote records and scene segments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import (
    ROOT, build_records, build_scenes, label_vocabulary, read_lines, scene_of,
)

WORK = ROOT / "work"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--max-turns", type=int, default=40)
    args = ap.parse_args()

    vdir = ROOT / "data" if args.volume == 1 else ROOT / "data" / f"volume{args.volume}"
    lines = read_lines(vdir / "novel.txt")
    recs = build_records(args.volume)
    scenes = build_scenes(lines, recs, max_turns=args.max_turns)
    where = scene_of(scenes)
    for r in recs:
        r["scene"] = where[r["d"]]

    out = WORK / f"vol{args.volume}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "quotes.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "scenes.json").write_text(
        json.dumps(scenes, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    vocab = label_vocabulary(recs)
    multi = sum(1 for r in recs if "|" in r["v1"])
    print(f"vol{args.volume}: quotes={len(recs)} scenes={len(scenes)} "
          f"multi={multi} ({100*multi/len(recs):.1f}%) labels={len(vocab)}")
    print("  scene turns: min=%d max=%d avg=%.1f" % (
        min(s["d_end"] - s["d_start"] + 1 for s in scenes),
        max(s["d_end"] - s["d_start"] + 1 for s in scenes),
        sum(s["d_end"] - s["d_start"] + 1 for s in scenes) / len(scenes),
    ))
    print("  top labels:", ", ".join(f"{k}({v})" for k, v in list(vocab.items())[:8]))


if __name__ == "__main__":
    main()
