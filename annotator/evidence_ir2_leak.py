"""证据链：核验 ir2 的 A 阶段输出是否与参考答案同源。

判据：A 阶段"改动过"的条目，若与答案的一致率接近 100%，
则模型不可能是在"独立判断"（独立判断的命中率应在 50-75% 量级）。
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402

W = ROOT / "work"


def main() -> None:
    tot_same = tot_n = 0
    print("=" * 78)
    print("证据 1：A 阶段『改动条目』与参考答案的一致率")
    print("=" * 78)
    for v in range(1, 6):
        reg = json.loads((W / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (W / f"vol{v}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        a = json.loads((W / "inline" / f"vol{v}_ir2_A.json").read_text(encoding="utf-8"))
        a = {int(k): x for k, x in a.items()}

        start = {}
        src = ROOT / "annotator" / "results" / f"baseline_vol{v}_final" / "raw_output.txt"
        for line in src.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                p, q = line.split("|", 1)
                k = p.lstrip("D").lstrip("0") or "0"
                try:
                    start[int(k)] = q.strip()
                except ValueError:
                    pass

        def cm(x: str, reg=reg) -> str:
            return resolve_label(x, reg) or x

        changed = [d for d in a if d in start and cm(a[d]) != cm(start[d])]
        hit = sum(1 for d in changed if cm(a[d]) == cm(gold.get(d, "@@")))
        print(f"vol{v}: A 改动 {len(changed):4d} 条，其中与答案一致 {hit:4d} 条 "
              f"= {100*hit/max(len(changed),1):5.1f}%")
        tot_same += hit
        tot_n += len(changed)
    print(f"合计 {tot_same}/{tot_n} = {100*tot_same/tot_n:.1f}%")
    print("（对照：A 阶段独立判断的历史命中率约 50–63%）")

    print()
    print("=" * 78)
    print("证据 2：C 阶段『成立』的裁决里，标签与原标注相同（虚采纳）的比例")
    print("=" * 78)
    from sens_client import parse_pipe_lines  # noqa: E402

    for v in range(1, 6):
        reg = json.loads((W / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
        p = W / "inline" / f"vol{v}_ir2_C.txt"
        cnt = same = 0
        a = json.loads((W / "inline" / f"vol{v}_ir2_A.json").read_text(encoding="utf-8"))
        a = {int(k): x for k, x in a.items()}

        def cm(x: str, reg=reg) -> str:
            return resolve_label(x, reg) or x

        for row in parse_pipe_lines(p.read_text(encoding="utf-8"), min_fields=2):
            if not row[0].upper().startswith("D"):
                continue
            if row[1].strip() != "成立":
                continue
            lab = row[2].strip() if len(row) > 2 else ""
            if not lab:
                continue
            cnt += 1
            try:
                d = int(row[0][1:])
            except ValueError:
                continue
            if cm(lab) == cm(a.get(d, "")):
                same += 1
        print(f"vol{v}: 成立 {cnt:3d} 条，其中标签与原标注相同 {same:3d} 条 "
              f"({100*same/max(cnt,1):.0f}%)")


if __name__ == "__main__":
    main()
