"""E1：A 从「裁决者」改成「结构分类器」。

设计依据：docs/reviews/E2_B只审diff_结果_2027-01-01.md 第 7 节
  - A 的失败 99.4% 是「人→无人称」，全部援引 A_RULES 规则 2 的「叙述给神态配的字幕式引号」
  - A 的「人名A→人名B」精确率 92%（11/12）→ A 在"选谁"上不差
  → 结论：A 不该做"这句算不算对白"的语义裁决，该做"这句属于哪类结构"的机械分类

三处改动：
  1. **任务性质**：不给"找错"任务，强制对每条给出结构类别（6 类）
  2. **分段**：按引语密度低谷切 8 段，全量输出（可算覆盖率）
  3. **硬卡覆盖率**：llm_layer 的 check_line_count，输出条数不对直接抛错

用法：
  python abc_e1.py --vol 4 --dry              # 只看分段边界
  python abc_e1.py --vol 4                    # 正式跑
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ROOT))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from sens_client import parse_pipe_lines  # noqa: E402
from tools.llm_layer import call, check_no_truncation, check_line_count  # noqa: E402
import inline_labels as il  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"
NON = "无人称引语"

# 六类结构 —— 关键：把"是否对白"拆成可由原文特征机械判定的类别
#
# ⚠️ v1 定义错误（已修正）：v1 把 D「叙述字幕」归入"无人称"，但复核发现
#    答案口径里「一副「……」的表情」这类条目是**归给主体**的：
#      D101「一副「早知道就不问了」的表情」→ 赫萝
#      D377「一副「那也是一段美好回忆」的表情」→ 艾凡
#    A 判 D 的 59 条里，答案有 33 条是人名（56%），只有 26 条是无人称。
#    旧映射 → 净 −21 条、破坏率 76.9%；改为 D→主体、仅 E→无人称 → 净 +1、破坏率 0%。
#    这也是 A_RULES 规则 2 第三条一直错的根因：它把"字幕"和"拟声"混为一谈。
CATS = {
    "A": "有明示说话人（紧邻出现「某某说/问/答/道/喊/喃/嘀咕/喃喃/心想」等）→ 必须填 who",
    "B": "独立成段对白（引号独占一行，或整行只有引语）→ 必须填 who",
    "C": "对话轮次可定（前后都是对白，按轮次交替推断）→ 必须填 who",
    "D": "有主体的非发声引语（心想/表情/眼神/模样/欲言/被谈论）→ **必须填 who**"
         "（主体就是那个「在想/在看/要这么说」的人）",
    "E": "纯拟声/环境声（「咚」「叩叩」「呜……」等无人类语义的声音）→ 不填 who，即无人称",
    "F": "拿不准（原文信息不足以判断，必须说明缺什么）→ 不填 who",
}

A_SYSTEM_E1 = (
    "你是小说引语的结构分类员。你**不判断对错、不修改标注**，"
    "只对每条引语给出结构类别。"
)

A_RULES_E1 = """
【任务】下面是本卷的第 {k} 段（共 {K} 段），本段包含 D{lo}–D{hi} 共 {n} 条引语。
每句「」引语后面紧跟形如 `<D1201|罗伦斯>` 的标记，竖线后是当前标注。

【你要做的唯一一件事】为**每一条**引语判定结构类别，从下面六类选一个，
**并且对 A/B/C/D 四类都要填出"主体是谁"**：

  A = 有明示说话人：紧邻上下文出现「某某说/问/答/道/喊/喃/嘀咕/喃喃」
  B = 独立成段对白：引号独占一行，或整行只有引语
  C = 对话轮次可定：前后都是对白，按轮次交替推断
  D = 有主体的非发声引语：心想、表情、眼神、模样、「仿佛在说」、欲言又止、
      被当作话题谈论的词句
      → **这一类也要填主体**：是谁在想/在看/想这么说。
      → 例：「罗伦斯暗自嘀咕说：「原来如此」」→ D 类，主体是**罗伦斯**
      → 例：「赫萝一副「早知道就不问了」的表情」→ D 类，主体是**赫萝**
  E = 纯拟声/环境声：「咚」「叩叩」「呜……」「啪唰」等无人类语义的声音
      → **这一类才是真正的无人称**，主体填 -
  F = 拿不准：原文确实不足，必须写出缺什么信息，主体填 -

【输出格式】必须**逐条覆盖本段全部 {n} 条**，一条都不能省略：
D编号|类别|主体是谁(A/B/C/D 类必填；E/F 类填 -)|原文依据(不超过20字)

示例：
D1201|A|罗伦斯|原文「罗伦斯说道」
D1202|D|赫萝|原文「赫萝一副「早知道就不问了」的表情」
D1203|E|-|原文「「咚」地一声」
D1204|D|罗伦斯|原文「罗伦斯暗自嘀咕说」
D1205|C|赫萝|原文「「咱觉得……」汝啊」轮次
D1206|F|-|缺前文，无法确定主体

【三条硬约束】
1. 输出条数必须等于 {n}，少一条都算失败。
2. **不要修改任何标注**，只输出类别与主体。你不负责判断当前标注对不对。
3. **只有 E 类（纯拟声/环境声）才是无主体的**。
   心想、表情、眼神、欲言但这些有"在想/在看/想说"的人 → 一律按 D 类，
   填出那个人的名字。把它们判成 E 类是最常见的错误。
"""


def load_start(vol: int) -> dict[int, str]:
    out = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


def split_segments(recs: list[dict], n_lines: int, k: int = 8) -> list[tuple[int, int]]:
    """按引语密度低谷切段，保证不切断对话。

    做法：把全书按行均分成 k 个窗口，在每个窗口边界附近 ±(窗口5%) 内
    找"引语条数最少"的行作为切点。这样切点落在叙述段而非对话中间。
    """
    per = n_lines / k
    cuts = [1]
    for i in range(1, k):
        target = int(per * i)
        span = max(1, int(per * 0.05))
        # 统计每行的引语条数
        cnt = {}
        for r in recs:
            cnt[r["line"]] = cnt.get(r["line"], 0) + 1
        best = None
        for ln in range(max(2, target - span), min(n_lines, target + span) + 1):
            c = cnt.get(ln, 0)
            if best is None or c < best[1]:
                best = (ln, c)
        if best:
            cuts.append(best[0])
    cuts.append(n_lines + 1)
    return [(cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--k", type=int, default=8, help="分段数")
    ap.add_argument("--pad", type=int, default=6, help="每段前后冗余行数，避免边界丢上下文")
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--tag", default="e1")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--max-out", type=int, default=12000)
    args = ap.parse_args()

    vol = args.vol
    recs = build_records(vol)
    by_line: dict[int, list[int]] = {}
    for r in recs:
        by_line.setdefault(r["line"], []).append(r["d"])
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    n_lines = len(lines)
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
    start = load_start(vol)

    from labels import resolve_label
    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    segs = split_segments(recs, n_lines, args.k)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"vol{vol}: {len(recs)} 条 / {n_lines} 行 → {len(segs)} 段", flush=True)

    seg_meta = []
    for i, (lo, hi) in enumerate(segs, 1):
        ids = [r["d"] for r in recs if lo <= r["line"] <= hi]
        seg_meta.append({"k": i, "lo": lo, "hi": hi, "ids": ids, "n": len(ids)})
        print(f"  段{i}: L{lo}–L{hi}  引语 {len(ids)} 条"
              f"（D{ids[0] if ids else '-'}–D{ids[-1] if ids else '-'}）", flush=True)
    tot = sum(s["n"] for s in seg_meta)
    print(f"  合计覆盖 {tot}/{len(recs)} 条", flush=True)
    if tot != len(recs):
        raise SystemExit(f"分段丢条：{tot} != {len(recs)}")
    if args.dry:
        return

    # ---------- 逐段跑 ----------
    all_rows: dict[int, dict] = {}
    usage_all = []
    for s in seg_meta:
        k, lo, hi, ids, n = s["k"], s["lo"], s["hi"], s["ids"], s["n"]
        if n == 0:
            continue
        # 渲染本段（含 pad 行冗余上下文，但只内联 ids 的标注）
        lo_p = max(1, lo - args.pad)
        hi_p = min(n_lines, hi + args.pad)
        parts = []
        for ln in range(lo_p, hi_p + 1):
            text = lines[ln - 1]
            if by_line.get(ln):
                it = iter(by_line[ln])

                def repl(m, it=it):
                    d = next(it, None)
                    if d is None:
                        return m.group(0)
                    return f"{m.group(0)}<D{d}|{start.get(d, '???')}>"
                text = il.QRE.sub(repl, text)
            parts.append(f"L{ln}: {text}")
        body = "\n".join(parts)
        rules = A_RULES_E1.format(k=k, K=len(seg_meta), lo=ids[0], hi=ids[-1], n=n)
        payload = f"{body}\n\n{rules}"
        tag = f"vol{vol}-{args.tag}-A-seg{k}"
        content, usage = call(
            args.model,
            [{"role": "system", "content": A_SYSTEM_E1},
             {"role": "user", "content": payload}],
            max_tokens=args.max_out, temperature=0.0, timeout=3600, tag=tag,
            task_key=f"{args.tag}:a:vol{vol}:seg{k}",
            self_check=lambda c, _n=n: check_no_truncation(c, {}) or check_line_count(_n, 0.05)(c),
        )
        (OUT / f"vol{vol}_{args.tag}_seg{k}_A.txt").write_text(content, encoding="utf-8")
        usage_all.append(usage)

        # 解析
        got = {}
        for p in parse_pipe_lines(content, min_fields=2):
            if not p[0].upper().startswith("D"):
                continue
            try:
                d = int(p[0][1:])
            except ValueError:
                continue
            cat = p[1].strip().upper()[:1]
            who = p[2].strip() if len(p) > 2 else "-"
            ev = p[3].strip() if len(p) > 3 else ""
            if d in ids:
                got[d] = {"cat": cat, "who": who, "ev": ev}
        cover = len(got) / n
        print(f"  段{k}: 输出 {len(got)}/{n} 条，覆盖率 {cover:.1%}，"
              f"comp={usage.get('completion_tokens')} prompt={usage.get('prompt_tokens')}", flush=True)
        all_rows.update(got)

    # ---------- 打分 ----------
    (OUT / f"vol{vol}_{args.tag}_cats.json").write_text(
        json.dumps({str(k): v for k, v in all_rows.items()}, ensure_ascii=False),
        encoding="utf-8")

    n = len(gold)
    cover_all = len(all_rows) / n
    # 由类别推导标签（v2 口径：只有 E 类才是无人称）
    #   A/B/C/D → 用 who（D 也要 who，因为"表情/心想"这类答案归主体）
    #   E       → 无人称引语
    #   F       → 弃权，保留原标注
    derived = dict(start)
    changed = []
    for d, v in all_rows.items():
        if d not in start:
            continue
        cat = v["cat"]
        who = v["who"]
        if cat == "E":
            new = NON
        elif cat in ("A", "B", "C", "D"):
            if who in ("-", ""):
                continue          # 没给 who，不给它机会乱改
            new = who
        else:
            continue              # F 弃权
        if new and new != start[d]:
            changed.append((d, start[d], new, cat, v["ev"]))
            derived[d] = new

    hit = sum(1 for d, o, nw, *_ in changed if cm(start[d]) != cm(gold[d]) and cm(nw) == cm(gold[d]))
    broke = sum(1 for d, o, nw, *_ in changed if cm(start[d]) == cm(gold[d]) and cm(nw) != cm(gold[d]))
    def score(lab):
        return sum(1 for d, g in gold.items() if lab.get(d) and cm(lab[d]) == cm(g))
    s0, s1 = score(start), score(derived)

    print(f"\n=== vol{vol} E1 结果 ===")
    print(f"覆盖率 {len(all_rows)}/{n} = {cover_all:.1%}")
    print(f"起点 {s0}/{n} = {100*s0/n:.2f}%  →  E1 后 {s1}/{n} = {100*s1/n:.2f}%  "
          f"净 {s1-s0:+d} 条")
    print(f"改动 {len(changed)} 条：改对 {hit}，改坏 {broke}，"
          f"破坏率 {100*broke/max(len(changed),1):.1f}%")
    import collections
    dirs = collections.Counter()
    for d, o, nw, cat, ev in changed:
        if nw == NON:
            dirs[f"{cat}:人→无人称"] += 1
        elif o == NON:
            dirs[f"{cat}:无人称→人"] += 1
        else:
            dirs[f"{cat}:人名A→B"] += 1
    print(f"改动方向：{dict(dirs)}")
    # 类别分布
    cd = collections.Counter(v["cat"] for v in all_rows.values())
    print(f"类别分布：{dict(cd)}")
    (OUT / f"vol{vol}_{args.tag}_final.json").write_text(
        json.dumps({str(k): v for k, v in derived.items()}, ensure_ascii=False), encoding="utf-8")
    print(f"\n判定：净收益 {s1-s0:+d} 条（需 >0）；破坏率 {100*broke/max(len(changed),1):.1f}%（需 <15%）；"
          f"覆盖率 {cover_all:.1%}（需 >95%）")
    ok = (s1 - s0) > 0 and broke / max(len(changed), 1) < 0.15 and cover_all > 0.95
    print(f"→ {'✅ 通过' if ok else '❌ 未通过'}")


if __name__ == "__main__":
    main()
