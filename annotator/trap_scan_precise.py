"""精确版陷阱扫描：只有"引号本身被语境框住"才算命中。

上一版用"上下文里出现关键词"做判据，噪声太大（220/394/361 条）。
这一版要求**引号与关键词在同一句、且距离很近**，才计为违规。

  规则 A（元语言）：引号所在句子内出现「这句/两个字/这个称呼/所谓/名为/形容/意思是」
                    且关键词在引号之外 → 答案应为 无人称引语
  规则 B（拟声）：引号内只有声音字，且所在句含「发出/声/响」→ 无人称引语
  规则 C（未出口）：引号所在句含「没有说/还来不及说/不确定…打算/发不出声」
  规则 D（转述）：引号所在句含「的意思/意思应该/指的是/那声」且引号在关键词之后

输出：work/trap_scan_precise.json
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"
NP = "无人称引语"
BREAK = "。！？!?；;\n"

A = re.compile(r"这句|这句话|两个字|三个字|这个称呼|所谓|名为|名叫|称为|字眼|"
               r"形容|意思是|说的是|一句")
B_CUE = re.compile(r"发出|声|响|声响")
C = re.compile(r"没有说|没说|还来不及说|来不及说|不打算说|不确定.{0,6}打不打算|发不出|说不出")
TRANS = re.compile(r"的意思|意思应该|指的是|那声|那一声")
SOUND = re.compile(r"^[咚唰锵啪哗砰吱嘎咔嗒轰沙啷叮哐噗嘶哒唔呜呼噜～~、，,]{1,8}$")


def clause(line: str, pos: int) -> tuple[str, int]:
    lo = 0
    for i in range(pos - 1, -1, -1):
        if line[i] in BREAK:
            lo = i + 1
            break
    hi = len(line)
    for i in range(pos + 1, len(line)):
        if line[i] in BREAK:
            hi = i
            break
    return line[lo:hi], lo


def main() -> None:
    hits = {"A_元语言": [], "B_拟声": [], "C_未出口": [], "D_转述": []}
    total = 0
    for vol in range(1, 6):
        lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
        recs = build_records(vol)
        gold = {}
        for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        for r in recs:
            d, q, ln = r["d"], r["quote"], r["line"]
            ans = gold.get(d, "")
            if ans == NP:
                continue
            total += 1
            text = lines[ln - 1]
            pos = text.find(q)
            if pos < 0:
                continue
            cl, base = clause(text, pos)
            q_lo, q_hi = pos - base, pos - base + len(q)
            body = q.strip("「」")
            # A: 元语言（关键词须在引号外，且同句）
            for m in A.finditer(cl):
                if not (q_lo <= m.start() < q_hi):
                    hits["A_元语言"].append((vol, d, ln, ans, body[:20], m.group()))
                    break
            # B: 拟声
            if len(body) <= 6 and SOUND.match(body.replace(" ", "")) and B_CUE.search(cl):
                hits["B_拟声"].append((vol, d, ln, ans, body, "发声线索"))
            # C: 未出口
            m = C.search(cl)
            if m and len(body) <= 16:
                hits["C_未出口"].append((vol, d, ln, ans, body[:20], m.group()))
            # D: 转述（关键词在引号之后）
            for m in TRANS.finditer(cl):
                if m.start() >= q_hi:
                    hits["D_转述"].append((vol, d, ln, ans, body[:20], m.group()))
                    break

    for k, rows in hits.items():
        print(f"\n=== {k}: {len(rows)} 条 ===")
        for row in rows[:10]:
            print(f"  vol{row[0]} D{row[1]} L{row[2]} 答案={row[3]} 「{row[4]}」 ← {row[5]}")
    (WORK / "trap_scan_precise.json").write_text(
        json.dumps({k: [list(r) for r in v] for k, v in hits.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n扫描（答案为人物的）{total} 条；命中合计 {sum(len(v) for v in hits.values())}")


if __name__ == "__main__":
    main()
