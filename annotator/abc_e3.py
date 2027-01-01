"""E3：候选集约束的二选一仲裁（在 365 条差异集上）。

背景：E1 证明纯A 从零标注 vs 起点的差异集 365 条里
  起点对/A错 222 条（60.8%，正类=应选起点）
  起点错/A对 120 条（32.9%，正类=应选 A）
  都错 23 条
盲采纳 -102；完美仲裁 +120。
盈亏平衡：净 = 143p - 222(1-p) = 365p - 222 → p > 60.8%。

三条硬约束（上层指定）：
  1. 封闭二选一，**不给 A 的理由**（E2 证明给了理由就抄）
  2. 异构模型：A 用 6.9-flash → 仲裁用 6.8-flash-lite / deepseek-flash
  3. 候选集作**软先验**，允许「都不对|正确人名」（候选集对答案只覆盖 66.5%，
     硬白名单会锁死 121 条真错，其中 47 条该判无人称）

用法：
  python abc_e3.py --vol 4 --n 20 --seed 1      # 小样本先验（两类各 10）
  python abc_e3.py --vol 4 --full               # 全量 133 条
  python abc_e3.py --vols 1 2 3 4 5 --full      # 五卷 365 条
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
from labels import resolve_label  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"
NON = "无人称引语"

ARB_SYSTEM = (
    "你是小说引语的终审仲裁员。你会看到一条引语的原文上下文、两个候选答案，"
    "以及该场景的出场人物参考。请判断哪一个候选更符合原文。"
)

ARB_RULES = """
【任务】下面是 {n} 条待仲裁的引语标注。每一条包含：
  - 编号
  - 原文上下文（该引语在上下文中以【本句】标出，前后各若干行）
  - 候选甲 / 候选乙：两个互相矛盾的答案
  - 本场景出场人物（**仅供参考，不是白名单**）

请为**每一条**判断哪个候选正确。

【判断依据】
1. **只依据原文**。看【本句】紧邻的叙述：谁说了话、谁做了动作、谁在回应谁。
2. 特别注意"X 说/道/问/回答/嘀咕/喃喃/心想/喊/叫"这类写法：
   **只要原文点名了 X，这句话就属于 X**，不管它是说出口的、心里想的、还是表情。
3. 「一副「……」的表情」「仿佛在说「……」的眼神」这类神态字幕，
   **归给做出那个神态的人**，不是"无人称引语"。
4. 只有原文纯属拟声（「咚」「叩叩」）、纯环境声、没有可挂靠的人物时，
   才判"无人称引语"。
5. 出场人物清单**只是参考**：清单外的人也可能正确；两个候选可能都不对。

【输出格式】必须**逐条**覆盖全部 {n} 条，一条都不能省略：
D编号|甲|理由(不超过20字)        ← 认为候选甲正确
D编号|乙|理由(不超过20字)        ← 认为候选乙正确
D编号|都不对|正确标签|理由       ← 两个都错，你给出真正答案
D编号|存疑|理由                  ← 原文确实不足以判断

不要表头、不要解释。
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


def build_diff_items(vol: int, start: dict, gold: dict, cm) -> list[dict]:
    """纯A 从零标注 vs 起点的差异集，带真值分类。"""
    pa = {int(k): v for k, v in json.loads(
        (OUT / f"vol{vol}_pureabc_A.json").read_text(encoding="utf-8")).items()}
    items = []
    for d in sorted(gold):
        a_lab = pa.get(d)
        if not a_lab or not start.get(d):
            continue
        if cm(a_lab) == cm(start[d]):
            continue
        # 确定性分类
        s_ok = cm(start[d]) == cm(gold[d])      # 起点对
        a_ok = cm(a_lab) == cm(gold[d])         # A 对
        items.append({
            "d": d,
            "opt_a": start[d],                   # 候选甲 = 起点
            "opt_b": a_lab,                      # 候选乙 = 纯A
            "s_ok": s_ok,
            "a_ok": a_ok,
            "truth": ("起点对" if s_ok else ("A对" if a_ok else "都错")),
        })
    return items


def render_items(vol: int, recs, lines, belong, items) -> str:
    """渲染待仲裁条目。

    ⚠️ 关键教训（第一版 s1 的失败原因）：第一版在上下文里内联了**起点标签**
    （`it["_ctx_labels"] = start`），等于告诉模型"周围全是甲的答案"，
    仲裁 19/20 全选甲，A对档准确率仅 10%。
    **这是把答案泄漏进 prompt —— E2 已犯过同类错误（给了 A 的理由），这是第三次。**

    修正：上下文**只给纯原文**，不内联任何标注。模型必须靠原文判断。
    """
    byd = {r["d"]: r for r in recs}
    parts = []
    for it in items:
        rec = byd[it["d"]]
        ln = rec["line"]
        lo, hi = max(1, ln - 8), min(len(lines), ln + 8)
        block = [f"L{L}: {lines[L - 1]}" for L in range(lo, hi + 1)]
        ps = belong.get(it["d"], [])
        parts.append(
            f"========== D{it['d']} ==========\n"
            f"选项甲 = {it['opt_a']}\n"
            f"选项乙 = {it['opt_b']}\n"
            f"本场景出场人物：{'、'.join(ps) if ps else '（未识别）'}\n"
            f"{chr(10).join(block)}\n"
            f"【本句】= L{ln}"
        )
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", type=int, default=[4])
    ap.add_argument("--n", type=int, default=0, help="0=全量；否则抽样 n 条（两类均衡）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="sensenova-6.8-flash-lite")
    ap.add_argument("--tag", default="e3")
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--batch", type=int, default=0,
                    help="每批条数；0=一次全量。实测 133 条一次（66K token）准确率 53.2%，"
                         "20 条 75% → 批量大会稀释注意力，建议 20-30")
    args = ap.parse_args()

    import random
    rnd = random.Random(args.seed)
    grand = []

    for vol in args.vols:
        recs = build_records(vol)
        lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
        reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
        cm = lambda x: resolve_label(x, reg) or x
        start = load_start(vol)
        # 场景参与人
        rp = WORK / f"vol{vol}/relations.json"
        belong = {}
        if rp.exists():
            rel = json.loads(rp.read_text(encoding="utf-8"))
            for s in rel.get("scenes") or []:
                for d in range(s["d_start"], s["d_end"] + 1):
                    belong[d] = s.get("participants", [])

        items = build_diff_items(vol, start, gold, cm)
        # 甲乙随机化：消除"位置偏置"（第一版 19/20 全选甲，一半原因在这里）
        rnd.shuffle(items)
        for i, it in enumerate(items):
            if i % 2 == 1:
                it["opt_a"], it["opt_b"] = it["opt_b"], it["opt_a"]
                it["swapped"] = True
            else:
                it["swapped"] = False
            it["orig_a"] = start[it["d"]] if not it["swapped"] else it["opt_b"]
            it["orig_b"] = it["opt_b"] if not it["swapped"] else it["opt_a"]
        # 保证 orig_a 恒为起点标签、orig_b 恒为纯A标签（不管甲乙怎么映射）
        for it in items:
            it["start_lab"] = start[it["d"]]
            it["pa_lab"] = it["opt_a"] if it["swapped"] else it["opt_b"]
        print(f"\nvol{vol}: 差异集 {len(items)} 条 "
              f"(起点对 {sum(1 for i in items if i['truth']=='起点对')} / "
              f"A对 {sum(1 for i in items if i['truth']=='A对')} / "
              f"都错 {sum(1 for i in items if i['truth']=='都错')})", flush=True)

        if args.n and args.n < len(items):
            # 两类均衡抽样（先抽样、后交换甲乙，避免顺序错乱）
            pos = [i for i in items if i["truth"] == "起点对"]
            neg = [i for i in items if i["truth"] == "A对"]
            k = args.n // 2
            picked = rnd.sample(pos, min(k, len(pos))) + rnd.sample(neg, min(k, len(neg)))
            picked.sort(key=lambda x: x["d"])
            items = picked
            print(f"  抽样 {len(items)} 条（起点对 {sum(1 for i in items if i['truth']=='起点对')} / "
                  f"A对 {sum(1 for i in items if i['truth']=='A对')}）", flush=True)

        # 甲乙随机化：消除位置偏置（第一版 19/20 全选甲）
        for i, it in enumerate(items):
            if i % 2 == 1:
                it["opt_a"], it["opt_b"] = it["opt_b"], it["opt_a"]
                it["swapped"] = True
            else:
                it["swapped"] = False
            it["start_lab"] = start[it["d"]]
            it["pa_lab"] = it["opt_a"] if it["swapped"] else it["opt_b"]
        # 落盘映射，供核验与复算
        (OUT / f"vol{vol}_{args.tag}_map.json").write_text(json.dumps(
            {str(it["d"]): {"a": it["opt_a"], "b": it["opt_b"], "start": it["start_lab"],
                            "pa": it["pa_lab"], "truth": it["truth"], "gold": gold[it["d"]]}
             for it in items}, ensure_ascii=False, indent=1), encoding="utf-8")

        # ---------- 分批调用（批量大会稀释注意力）----------
        content = ""
        usage_all = []
        if args.batch and args.batch < len(items):
            batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
            print(f"  分批：{len(items)} 条 → {len(batches)} 批（每批 ≤{args.batch}）", flush=True)
        else:
            batches = [items]

        for bi, bch in enumerate(batches, 1):
            body = render_items(vol, recs, lines, belong, bch)
            rules = ARB_RULES.format(n=len(bch))
            payload = f"共 {len(bch)} 条待仲裁。\n\n{body}\n\n{rules}"
            est = int(len(payload) * 0.64)
            part, usage = call(
                args.model,
                [{"role": "system", "content": ARB_SYSTEM},
                 {"role": "user", "content": payload}],
                max_tokens=8000, temperature=0.0, timeout=1800,
                tag=f"vol{vol}-{args.tag}-ARB-b{bi}",
                task_key=f"{args.tag}:arb:vol{vol}:b{bi}:n{len(bch)}",
                self_check=lambda c, _n=len(bch): check_no_truncation(c, {})
                or check_line_count(_n, 0.05)(c),
            )
            usage_all.append(usage)
            content += part + "\n"
            print(f"    批{bi}: {len(bch)} 条，prompt≈{est} token，"
                  f"comp={usage.get('completion_tokens')}", flush=True)
        (OUT / f"vol{vol}_{args.tag}_arb.txt").write_text(content, encoding="utf-8")
        usage = {"prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage_all),
                 "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage_all)}

        # 解析 + 计分
        byd = {it["d"]: it for it in items}
        verdict = {}
        for p in parse_pipe_lines(content, min_fields=2):
            if not p[0].upper().startswith("D"):
                continue
            try:
                d = int(p[0][1:])
            except ValueError:
                continue
            if d in byd:
                verdict[d] = p[1].strip()
        print(f"  输出覆盖 {len(verdict)}/{len(items)} = {100*len(verdict)/len(items):.1f}%",flush=True)

        # 采纳：甲/乙映射回 起点/A（考虑交换）
        final = dict(start)
        n_pick_start = n_pick_pa = n_dunno = n_both = 0
        rows3 = {}
        for p in parse_pipe_lines(content, min_fields=3):
            if p[0].upper().startswith("D") and p[0][1:].isdigit():
                rows3.setdefault(int(p[0][1:]), p)
        for d, it in byd.items():
            v = verdict.get(d)
            if v == "甲":
                lab = it["opt_a"]
            elif v == "乙":
                lab = it["opt_b"]
            elif v == "都不对":
                lab = rows3.get(d, [None, None, None])
                lab = lab[2].strip() if len(lab) > 2 and lab[2] else ""
                if lab and lab != "-":
                    final[d] = lab
                    n_both += 1
                continue
            else:                      # 存疑/未答 → 保守保留起点
                n_dunno += 1
                continue
            if lab == it["start_lab"]:
                n_pick_start += 1
            elif lab == it["pa_lab"]:
                n_pick_pa += 1
            final[d] = lab
        s0 = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
        s1 = sum(1 for d, g in gold.items() if cm(final.get(d, "")) == cm(g))
        # 分两档准确率
        # ⚠️ 必须用「实际选到的标签 vs gold」判定，不能用甲/乙符号：
        #    甲乙已随机化，把"乙"当成恒等于纯A 是错的（v3 主脚本曾因此报 40%/40%，
        #    逐条复算真实为 100%/50%、净 +5、破坏 0）。
        tiers = {"起点对": [0, 0], "A对": [0, 0], "都错": [0, 0]}
        for d, it in byd.items():
            v = verdict.get(d)
            t = it["truth"]
            tiers[t][1] += 1
            if v == "甲":
                chosen = it["opt_a"]
            elif v == "乙":
                chosen = it["opt_b"]
            elif v == "都不对":
                r3 = rows3.get(d)
                chosen = r3[2].strip() if r3 and len(r3) > 2 and r3[2] else ""
                if chosen in ("", "-"):
                    chosen = None
            else:
                chosen = None
            if chosen is not None and cm(chosen) == cm(gold[d]):
                tiers[t][0] += 1
        print(f"  选择分布：选起点 {n_pick_start}，选纯A {n_pick_pa}，都不对 {n_both}，"
              f"存疑/未答 {n_dunno}", flush=True)
        for t, (ok, n) in tiers.items():
            if n:
                print(f"    {t} 档 {n} 条，仲裁选对 {ok} = {100*ok/n:.1f}%", flush=True)
        print(f"  净收益 {s1-s0:+d} 条（占差异集 {100*(s1-s0)/max(len(items),1):+.1f}%）", flush=True)
        grand.append((vol, len(items), s0, s1, n_pick_start, n_pick_pa, n_dunno, n_both, tiers,
                      usage.get("prompt_tokens"), usage.get("completion_tokens")))

    if len(grand) > 1:
        print("\n" + "=" * 70)
        tn = ts0 = ts1 = 0
        for (vol, n, s0, s1, *_rest) in grand:
            print(f"  vol{vol}: 差异 {n}，净 {s1-s0:+d}")

    # 汇总两档准确率
    if grand:
        tot_t = {"起点对": 0, "A对": 0, "都错": 0}
        tot_n = {"起点对": 0, "A对": 0, "都错": 0}
        for g in grand:
            for k, (ok, n) in g[8].items():
                tot_t[k] += ok
                tot_n[k] += n
        print("\n=== 汇总（两档分开报，上层要求）===")
        for k in ("起点对", "A对", "都错"):
            if tot_n[k]:
                print(f"  {k} 档：{tot_t[k]}/{tot_n[k]} = {100*tot_t[k]/tot_n[k]:.1f}%")
        p_overall = (tot_t["起点对"] + tot_t["A对"]) / max(tot_n["起点对"] + tot_n["A对"], 1)
        print(f"  两档合计准确率 {100*p_overall:.1f}%（盈亏平衡 60.8%）")


if __name__ == "__main__":
    main()
