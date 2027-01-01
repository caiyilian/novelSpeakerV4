"""核查 E2 全部调用的空输出情况。

按 tag 过滤 work/_usage.jsonl，找出 completion_tokens < 20 且 finish_reason=stop 的记录。
E2 的 tag 形态：
  vol{N}-e2-B-run{R} / vol{N}-e2-C-run{R} / vol{N}-e2-A
  vol{N}-e2b-B-run{R} / ... / vol{N}-e2c-...
"""
import json, pathlib, collections, re, sys

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
LOG = ROOT / "work" / "_usage.jsonl"


def main():
    pats = sys.argv[1:] or ["e2", "e2b", "e2c", "diag-b-raft", "e2-tokprobe"]
    rows = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        tag = str(r.get("tag", ""))
        if any(p in tag for p in pats):
            rows.append(r)
    print(f"匹配 E2 相关调用 {len(rows)} 条\n")
    by_tag = collections.defaultdict(list)
    for r in rows:
        by_tag[r.get("tag", "")].append(r)
    empty = 0
    print(f"{'tag':<40}{'n':>4}{'空<20':>7}{'最小comp':>9}{'finish':<12}{'prompt':>9}")
    for tag in sorted(by_tag):
        rs = by_tag[tag]
        comps = [r.get("completion_tokens") or 0 for r in rs]
        e = sum(1 for c in comps if c < 20)
        empty += e
        fr = ",".join(sorted({str(r.get("_finish_reason") or r.get("finish_reason") or "?") for r in rs}))
        px = [r.get("prompt_tokens") or 0 for r in rs]
        flag = "  ← 空！" if e else ""
        print(f"{tag:<40}{len(rs):>4}{e:>7}{min(comps):>9}{fr[:11]:<12}{max(px):>9}{flag}")
    print(f"\n合计空输出 {empty}/{len(rows)} = {100*empty/max(len(rows),1):.1f}%")


main()
