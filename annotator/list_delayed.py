"""List errors whose gold name never appears in the ±N window (delayed refs)."""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
from dataset import ROOT, build_records, read_lines  # noqa: E402


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    radius = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    show = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    hits = []
    for v in range(1, 6):
        lines = read_lines(ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt"))
        recs = {r["d"]: r for r in build_records(v)}
        gold = {}
        for line in (ROOT / f"work/vol{v}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        pred = {}
        path = ANN / "results" / f"baseline_vol{v}_{tag}" / "raw_output.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    pred[int(a.lstrip("D"))] = b.strip()
                except ValueError:
                    pass
        for d, r in recs.items():
            g, p = gold.get(d), pred.get(d)
            if not g or not p or p == g or g == "无人称引语":
                continue
            lo, hi = max(1, r["line"] - radius), min(len(lines), r["line"] + radius)
            window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
            if g not in window:
                hits.append((v, d, g, p, r["quote"][:28]))
    print(f"跑 {tag}：名字不在 ±{radius} 行内的错误 = {len(hits)}")
    print("按预测标签分布：", collections.Counter(h[3] for h in hits).most_common(10))
    print("按答案标签分布：", collections.Counter(h[2] for h in hits).most_common(10))
    for h in hits[:show]:
        print(f"  vol{h[0]} D{h[1]} gold={h[2]} pred={h[3]} | {h[4]}")


if __name__ == "__main__":
    main()
