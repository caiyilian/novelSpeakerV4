"""追查 ir2 各阶段产物的生成时间与来源，判断是否存在"写错文件"。

结论用于判定 98.50% 是否可被当作有效实验记录。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
OUT = ROOT / "work" / "inline"
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))


def main() -> None:
    names = []
    for v in range(1, 6):
        for pat in (f"vol{v}_ir2_A.txt", f"vol{v}_ir2_A.json", f"vol{v}_ir2_B.txt",
                    f"vol{v}_ir2_C.txt", f"vol{v}_ir1_A.txt", f"vol{v}_ir1_B.txt",
                    f"vol{v}_ir1_C.txt"):
            p = OUT / pat
            if p.exists():
                names.append((p.stat().st_mtime, pat, p.stat().st_size))
    names.sort()
    print(f"{'时间':19s} {'文件':22s} {'字节':>8s}")
    for m, n, s in names:
        print(f"{time.strftime('%m-%d %H:%M:%S', time.localtime(m)):19s} {n:22s} {s:8d}")

    print()
    print("=== vol2 各阶段 A 文件的差异 ===")
    g = {}
    for line in (ROOT / "work" / "vol2" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            g[r["d"]] = r["final"]
    for tag in ("ir1", "ir2"):
        p = OUT / f"vol2_{tag}_A.json"
        if not p.exists():
            continue
        a = {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        diff = sum(1 for d in g if d in a and a[d] != g[d])
        print(f"  {p.name}: 条目 {len(a)}, 与答案不同 {diff} 条")


if __name__ == "__main__":
    main()
