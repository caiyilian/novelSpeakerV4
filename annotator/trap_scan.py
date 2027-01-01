"""用六类"陷阱"对全部 7009 条做机械扫描，找出答案可能违反这些规则的行。

六类陷阱（由两轮子代理复核归纳，全部有原文级判据）：
  T1 元语言引用   「这句话」「这两个字」「这个称呼」「所谓」「名为」「形容」+ 短引语
  T2 纯拟声       引号内只有声音字
  T3 未出口的话   「没有说」「还来不及说」「不确定…打不打算说」「心里想着」
  T4 转述他人意思 「觉得 X 的意思」「明白 X 是指」「X 那声」「X 说的」
  T5 神态比拟     「像是在说」「一副『X』的样子/表情」（若主体明确→归主体，不算违规）
  T6 回忆引用     「记起…说的」「听到…说的那声」

输出：每类命中的条目 + 当前答案 + 建议（是否可能违规）。
只做筛查，不自动改答案。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"

NP = "无人称引语"

T1 = re.compile(r"这句|这句话|两个字|三个字|这个词|这个字|这个称呼|所谓|一句|写着|"
                r"名为|名叫|称为|叫做|字眼|名词|引述|形容|说法")
T2 = re.compile(r"^[咚唰锵啪哗砰吱嘎咔嗒轰沙啷叮哐噗嘶哒唔呜呼噜～~、，,]{1,8}$")
T3 = re.compile(r"没有说|没说|还来不及说|来不及说|不确定.{0,6}打不打算|不打算说|"
                r"心里想着|心想|暗自|没有出声|发不出|说不出")
T4 = re.compile(r"的意思|意思应该|明白.{0,6}是指|指的是|那声|那一声|说的那|"
                r"口中说|转述|所谓的")
T5 = re.compile(r"像是在说|仿佛在说|一副.{0,4}的模样|一副.{0,4}的表情|"
                r"仿佛.{0,6}似的|像是.{0,6}似的")
T6 = re.compile(r"记起|回想起|想起.{0,10}说|听到.{0,6}说|他说过|她说过|你说过")


def near(lines, ln, pat, w=2):
    lo, hi = max(1, ln - w), min(len(lines), ln + w)
    return "\n".join(lines[k - 1] for k in range(lo, hi + 1))


def main() -> None:
    hits = defaultdict(list)
    stats = Counter()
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
            body = q.strip("「」")
            stats["total"] += 1
            if len(body) > 20:
                continue  # 长引语基本是真台词，跳过元语言/拟声筛查
            ctx = near(lines, ln, None)
            # T1
            if T1.search(ctx) and ans != NP:
                hits["T1_元语言但答案是人"].append((vol, d, ln, ans, body[:20],
                                                 T1.search(ctx).group()))
            # T2
            if T2.match(body.replace(" ", "")) and ans != NP:
                hits["T2_拟声但答案是人"].append((vol, d, ln, ans, body, ""))
            # T3
            m = T3.search(ctx)
            if m and ans != NP and len(body) <= 12:
                hits["T3_未出口但答案是人"].append((vol, d, ln, ans, body[:20], m.group()))
            # T4
            m = T4.search(ctx)
            if m and ans != NP:
                hits["T4_转述但答案是人"].append((vol, d, ln, ans, body[:20], m.group()))
            # T6
            m = T6.search(ctx)
            if m and ans != NP:
                hits["T6_回忆引用但答案是人"].append((vol, d, ln, ans, body[:20], m.group()))
            # 反向：答案是无人称但上下文有明确发声动作
            if ans == NP and len(body) <= 12:
                if re.search(r"说道|问道|答道|回答|喊道|开口说|喃喃|嘟囔", near(lines, ln, None, 1)):
                    hits["T7_答案是无人称但紧邻有发声动作"].append(
                        (vol, d, ln, ans, body[:20], ""))

    for k, rows in hits.items():
        print(f"\n=== {k}: {len(rows)} 条 ===")
        for row in rows[:8]:
            print(f"  vol{row[0]} D{row[1]} L{row[2]} 答案={row[3]} 「{row[4]}」 关键词={row[5]}")
    (WORK / "trap_scan.json").write_text(
        json.dumps({k: [list(r) for r in v] for k, v in hits.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n总计扫 {stats['total']} 条")


if __name__ == "__main__":
    main()
