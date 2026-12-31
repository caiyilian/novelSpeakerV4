"""Report actual request sizes per stage, from the usage log."""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "work" / "_usage.jsonl"


def main() -> None:
    rows = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    rows = [r for r in rows if r.get("prompt_tokens")]
    print(f"总请求数 {len(rows)}")

    groups = collections.defaultdict(list)
    for r in rows:
        tag = r.get("tag") or ""
        for key in ("swarm", "audit9", "audit", "blind", "cand", "verify", "cont", "evidence"):
            if key in tag:
                groups[key].append(r["prompt_tokens"])
                break
        else:
            groups["其他"].append(r["prompt_tokens"])

    for key, vals in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        vals.sort()
        n = len(vals)
        print(f"{key:<10} n={n:5d}  中位 {vals[n//2]:>7}  p90 {vals[int(n*0.9)]:>7}  "
              f"最大 {vals[-1]:>7}")

    swarm_by_model = collections.defaultdict(list)
    for r in rows:
        if "swarm" in (r.get("tag") or ""):
            swarm_by_model[r.get("model", "?")].append(r["prompt_tokens"])
    print("\n蜂群按模型：")
    for m, vals in swarm_by_model.items():
        vals.sort()
        n = len(vals)
        print(f"  {m:<28} n={n:4d} 中位 {vals[n//2]:>6} 最大 {vals[-1]:>6}")


if __name__ == "__main__":
    main()
