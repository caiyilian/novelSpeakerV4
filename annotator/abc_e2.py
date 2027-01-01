"""E2 实验：B 只审 A 的 diff + C 异构三态。

设计依据：docs/reviews/ABC方案审计_实现层复盘_2027-01-01.md 第 5 节 E2 / E3。

问题：现版 B（整卷挑错）88% 的举报落在 A 改动上，但它**从不知道**哪些被改过；
      现版 C 与 A 同模型，且闸门 3 强制"C 标签 == B 标签"，实测 88–100% 直接抄 B。

本脚本的三处改造：
  1. B 的输入 = A 的 diff 清单 + 每条前后各 8 行原文（不再是整卷）。任务从
     "稀有事件检测"变成"逐条判定给定候选"，输入从 70K 降到 ~15K。
  2. B 输出三态：正确 / 错误 / 存疑，强制覆盖每一条。
  3. C 换异构模型（sensenova-6.8-flash-lite）+ 三态输出（成立/驳回/存疑）；
     删掉"C 必须等于 B"的硬闸门，改为记录分歧用于分析。

用法：
  python abc_e2.py --vols 3 4 5 --runs 1 2 --tag e2a1     # 复用已有 A 产物
  python abc_e2.py --vols 4 --runs 0 --tag e2a0           # 自己跑 A（run 0 = 新跑）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_review as irv  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"

# ---------------------------------------------------------------- prompts --


B_SYSTEM_DIFF = (
    "你是严格的校对员。你会看到一小批**刚被修改过**的说话人标注，以及每条的原文上下文。"
    "请逐条判断这个修改是对还是错。"
)

B_RULES_DIFF = """
【任务】下面是本卷中**刚刚被另一名标注员修改过**的 N 条引语标注。
每一条给出：编号、原标签、新标签、以及该句在原文中前后各若干行的上下文
（该引语在上下文中以【本句】标出）。

你的任务：**只判断这些修改对不对**，不要管上下文里其他句子的标注
（那些未被修改，不在你职责范围内）。

【判断要点】
1. 看【本句】紧邻的叙述：谁说了话、谁做了动作、谁在回应谁。
2. 注意"暗自嘀咕说""在心中喃喃说""低声道"这类写法——**只要原文给了明确主体，
   就是该主体说的**，不是"无人称引语"。
3. 只有原文纯属环境声、纯拟声、或被当作语言材料谈论（「这句」「所谓」「名为」），
   才是"无人称引语"。
4. 叙述给神态/姿态配的字幕式引号（"一副「……」的表情"），若原文没有点名主体，
   通常应判无人称；**但有主体时归主体**。
5. 同一角色全卷用统一称呼（本名优先）。

【输出格式】必须**逐条**覆盖上面清单的全部 N 条，一条都不能省略：
D编号|正确|理由（不超过25字）
D编号|错误|你认为正确的标签|理由（不超过25字）
D编号|存疑|理由（不超过25字）

判「正确」= 新标签是对的；判「错误」= 新标签是错的，应当回退或改成你给的那个；
判「存疑」= 原文信息确实不足以判断，宁可判存疑也不要瞎猜。
不要表头、不要解释、不要输出清单之外的编号。
"""

C_SYSTEM_TRI = (
    "你是终审法官。你会看到一批刚被修改过的标注、原文上下文，以及一位校对员的意见。"
    "请独立判断每条修改是否成立，不要因为校对员说得确定就跟随。"
)

C_RULES_TRI = """
【任务】下面是 N 条**刚被修改过**的标注，每条包含：
原文上下文（【本句】为被修改的句子）、原标签、新标签、以及校对员 B 的意见。

请**逐条独立判断**这个修改是否成立。

【判断标准】
1. **只依据原文**。校对员说得很确定的，也可能错；请自己看上下文。
2. 若 B 判「正确」但你看出原文并不支持，判「驳回」。
3. 若 B 判「错误」但你看出新标签其实是对的，判「成立」（即保留修改）。
4. 若上下文确实不足以判断，判「存疑」，不要靠猜测。
5. "同一个人的不同称呼"是写法差异，不是错误。

【输出格式】必须**逐条**覆盖全部 N 条：
D编号|成立|理由（不超过25字）
D编号|驳回|理由（不超过25字）
D编号|存疑|理由（不超过25字）

判「成立」= 保留 A 的新标签；判「驳回」= 回退到原标签；判「存疑」= 交给人看。
不要表头、不要解释。
"""


# ------------------------------------------------------------------ utils --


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


def parse_a_diff(a_text: str, start: dict[int, str]) -> tuple[list[dict], int, int]:
    """从 A 的原始输出解析出「实际生效的改动」。

    返回 (diffs, n_output_lines, n_equivalent)。
    n_equivalent = 输出了但与当前标注等价的条目数（这类不算改动，历史上 vol3 fix2 有 78 条）。
    """
    n_lines = 0
    n_equiv = 0
    diffs: dict[int, dict] = {}
    for parts in parse_pipe_lines(a_text, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        n_lines += 1
        new = parts[1].strip()
        if not new or d not in start:
            continue
        if new == start[d]:
            n_equiv += 1
            continue
        diffs.setdefault(d, {
            "d": d,
            "old": start[d],
            "new": new,
            "a_reason": parts[2].strip() if len(parts) > 2 else "",
        })
    # 按编号排序，保证 prompt 稳定（便于复跑对比）
    return [diffs[k] for k in sorted(diffs)], n_lines, n_equiv


def render_context(vol: int, lines: list[str], recs_by_line: dict, items: list[dict],
                   labels_for_ctx: dict[int, str], pad: int = 8, near: int = 3) -> str:
    """为每条 diff 渲染「前 pad 行 + 本行（标出【本句】）+ 后 pad 行」。

    两段式（省 token + 减少干扰）：
      - 距被审句 ≤ near 行：内联标注 `「…」<D编号|标注>`（就近证据，最高价值）
      - 距被审句 > near 行：只保留原文，**不内联标注**（避免把"还没动的条目"
        当成待举报目标——上一版全量 B 就是这样被上下文里的静态错误带偏的）
    相邻条目若上下文重叠，合并成一个块输出。
    """
    by_d: dict[int, dict] = {r["d"]: r for r in recs_by_line["all"]}
    blocks = []
    for it in items:
        rec = by_d[it["d"]]
        ln = rec["line"]
        lo, hi = max(1, ln - pad), min(len(lines), ln + pad)
        merged = False
        for b in blocks:
            if not (hi < b["lo"] - 1 or lo > b["hi"] + 1):
                b["lo"] = min(b["lo"], lo)
                b["hi"] = max(b["hi"], hi)
                b["items"].append(it)
                merged = True
                break
        if not merged:
            blocks.append({"lo": lo, "hi": hi, "items": [it]})

    out_parts = []
    for bi, b in enumerate(blocks):
        focus = {it["d"]: by_d[it["d"]]["line"] for it in b["items"]}
        focus_lines = set(focus.values())
        out_parts.append(f"--- 上下文块 {bi + 1}（L{b['lo']}–L{b['hi']}，"
                         f"本块待审 {len(b['items'])} 条："
                         f"{'、'.join('D%d' % it['d'] for it in b['items'])}）---")
        for ln in range(b["lo"], b["hi"] + 1):
            text = lines[ln - 1]
            ids = recs_by_line["by_line"].get(ln, [])
            # 只有落在任一待审句 ±near 内的行才内联标注
            near_any = any(abs(ln - fl) <= near for fl in focus_lines)
            if ids and near_any:
                it = iter(ids)

                def repl(m, it=it):
                    d = next(it, None)
                    if d is None:
                        return m.group(0)
                    return f"{m.group(0)}<D{d}|{labels_for_ctx.get(d, '???')}>"
                text = il.QRE.sub(repl, text)
            mark = "【本句】" if ln in focus_lines else ""
            out_parts.append(f"L{ln}: {text}{mark}")
    return "\n".join(out_parts)


def render_diff_list(items: list[dict], pad: int, hide_a_reason: bool = True) -> str:
    """输出待审清单。

    ⚠️ 关键教训（第一版 e2a1 的失败原因）：
    第一版把 `A的理由` 一起写进清单，结果 B 有 0–87% 的理由与 A **逐字相同**，
    B 等于在复述 A 的裁定口径 → 召回 0.3%。
    `A_RULES` 本身就是 A 的行为规格，而 A 的失败正是"机械套用规则 2"；
    把 A 的理由转述给 B，等于让 B 也用同一条规则再判一遍 → 同源。
    因此默认 **hide_a_reason=True**：只给原标签→新标签，不给任何理由，
    让 B 完全依据原文上下文独立判断。
    """
    rows = [f"【待审清单】共 {len(items)} 条（只给「原标签→新标签」，不给修改理由）："]
    for it in items:
        if hide_a_reason:
            rows.append(f"D{it['d']}|原标签={it['old']}|新标签={it['new']}")
        else:
            r = it["a_reason"] or "（A 未给理由）"
            rows.append(f"D{it['d']}|原标签={it['old']}|新标签={it['new']}|A的理由={r}")
    return "\n".join(rows)


def pipe_rows(text: str) -> list[list[str]]:
    return [p for p in parse_pipe_lines(text, min_fields=2)
            if p[0].upper().startswith("D") and p[0][1:].isdigit()]


# ------------------------------------------------------------------- main --


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--runs", nargs="+", type=int, default=[1, 2], help="复用 vol{n}_fix{r}_A.txt；0=新跑 A")
    ap.add_argument("--tag", default="e2")
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--model-a", default="sensenova-6.9-flash")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.8-flash-lite")
    ap.add_argument("--dry", action="store_true", help="只构建 prompt 并统计 token，不调模型")
    ap.add_argument("--show-a-reason", action="store_true",
                    help="把 A 的理由一并给 B（第一版默认如此，实测导致 B 复述 A，勿用）")
    ap.add_argument("--b-model-list", nargs="+", default=None,
                    help="一次跑多个 B 模型，格式 name:model（如 base:deepseek-flash）")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    grand = []

    for vol in args.vols:
        recs = build_records(vol)
        by_line: dict[int, list[int]] = {}
        for r in recs:
            by_line.setdefault(r["line"], []).append(r["d"])
        recs_ctx = {"all": recs, "by_line": by_line}
        lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
        reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
        cm = lambda x: resolve_label(x, reg) or x
        n = len(gold)
        start = load_start(vol)

        def score(lab: dict[int, str]) -> int:
            return sum(1 for d, g in gold.items()
                       if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

        s0 = score(start)
        print(f"\n===== vol{vol} n={n} 起点 {s0}/{n}={100*s0/n:.2f}% =====", flush=True)

        for run in args.runs:
            t0 = time.time()
            # ---------- 取 A 产物 ----------
            if run == 0:
                text0 = il.render(vol, start)
                a_raw, ua = chat(args.model_a,
                                 [{"role": "system", "content": irv.A_SYSTEM},
                                  {"role": "user", "content": f"{text0}\n\n{irv.A_RULES}"}],
                                 max_tokens=30000, temperature=0.0, timeout=3600,
                                 tag=f"vol{vol}-{args.tag}-A")
                atxt = OUT / f"vol{vol}_{args.tag}_A.txt"
                atxt.write_text(a_raw, encoding="utf-8")
                print(f"  [A新跑] {round(time.time()-t0,1)}s prompt={ua.get('prompt_tokens')} "
                      f"completion={ua.get('completion_tokens')}", flush=True)
                a_src = atxt
            else:
                a_src = OUT / f"vol{vol}_fix{run}_A.txt"

            a_text = a_src.read_text(encoding="utf-8")
            diffs, n_lines, n_equiv = parse_a_diff(a_text, start)

            # ---------- 自检 ----------
            if n_lines == 0:
                print(f"  [RUN{run}] A 输出 0 行，跳过（{a_src.name}）", flush=True)
                continue
            after_a = dict(start)
            hit_a = broke_a = 0
            for it in diffs:
                d = it["d"]
                before_ok = cm(after_a[d]) == cm(gold[d])
                after_a[d] = it["new"]
                after_ok = cm(after_a[d]) == cm(gold[d])
                it["real_ok"] = after_ok          # 改动后是否与答案一致
                it["was_ok"] = before_ok          # 改之前本来就是对的
                if after_ok and not before_ok:
                    hit_a += 1
                if before_ok and not after_ok:
                    broke_a += 1
            s1 = score(after_a)
            print(f"  [RUN{run}] A 输出 {n_lines} 行，等价 {n_equiv}，"
                  f"**实际改动 {len(diffs)} 条**（改对 {hit_a}，改坏 {broke_a}）"
                  f" → A后 {100*s1/n:.2f}%", flush=True)
            if len(diffs) != n_lines - n_equiv:
                raise SystemExit(f"  自检失败：改动 {len(diffs)} != 输出 {n_lines} - 等价 {n_equiv}")
            if not diffs:
                print(f"  [RUN{run}] 无改动，B/C 无事可做", flush=True)
                grand.append((vol, run, n, s0, s1, s1, s1, 0, 0, 0, 0, 0, 0, 0, 0))
                continue

            # ---------- 构建 B 的输入 ----------
            ctx = render_context(vol, lines, recs_ctx, diffs, after_a, pad=args.pad)
            dlist = render_diff_list(diffs, args.pad, hide_a_reason=not args.show_a_reason)
            b_payload = f"{dlist}\n\n{ctx}\n\n{B_RULES_DIFF}"
            # token 粗估：中文约 0.64 token/char（见 work/measure_context_vol2.json）
            est_b = int(len(b_payload) * 0.64)
            print(f"  [RUN{run}] B 输入 {len(b_payload)} 字符 ≈ {est_b} token"
                  f"（对比整卷 70K，降 {100 - 100*est_b/70000:.0f}%）", flush=True)
            if args.dry:
                (OUT / f"vol{vol}_{args.tag}_b_prompt_run{run}.txt").write_text(
                    b_payload, encoding="utf-8")
                continue

            b_raw, ub = chat(args.model_b,
                             [{"role": "system", "content": B_SYSTEM_DIFF},
                              {"role": "user", "content": b_payload}],
                             max_tokens=20000, temperature=0.0, timeout=1800,
                             tag=f"vol{vol}-{args.tag}-B-run{run}")
            (OUT / f"vol{vol}_{args.tag}_run{run}_B.txt").write_text(b_raw, encoding="utf-8")

            # ---------- 解析 B，算混淆矩阵 ----------
            by_d = {it["d"]: it for it in diffs}
            b_verdict: dict[int, str] = {}
            b_new: dict[int, str] = {}
            for p in pipe_rows(b_raw):
                d = int(p[0][1:])
                if d not in by_d:
                    continue
                v = p[1].strip()
                b_verdict[d] = v
                if v == "错误" and len(p) > 2:
                    b_new[d] = p[2].strip()
            conf = {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "UNK": 0}
            # 定义：真实标签 = 这次 A 改动是否「改坏」（was_ok=True → 应该被驳回）
            #   改坏(应驳回) = 正类；判"错误" = 检出正类
            for d, it in by_d.items():
                v = b_verdict.get(d)
                if v == "存疑" or v is None:
                    conf["UNK"] += 1
                    continue
                if it["was_ok"]:            # 应该驳回
                    conf["TP" if v == "错误" else "FN"] += 1
                else:                       # 改动是对的，应该判正确
                    conf["TN" if v == "正确" else "FP"] += 1
            n_bad = sum(1 for it in diffs if it["was_ok"])
            n_good = len(diffs) - n_bad
            rec = conf["TP"] / n_bad if n_bad else float("nan")
            fpr = conf["FP"] / n_good if n_good else float("nan")
            prec = conf["TP"] / (conf["TP"] + conf["FP"]) if (conf["TP"] + conf["FP"]) else float("nan")
            cover = (len(b_verdict) + conf["UNK"]) / len(diffs)
            print(f"  [RUN{run}] B 覆盖 {len(b_verdict)}/{len(diffs)} "
                  f"| 改动中真坏 {n_bad}、真好 {n_good} "
                  f"| TP {conf['TP']} FN {conf['FN']} FP {conf['FP']} TN {conf['TN']} 存疑 {conf['UNK']}\n"
                  f"            召回 {rec:.1%} 误驳 {fpr:.1%} 精确 {prec:.1%}", flush=True)

            # ---------- 应用 B 的裁决（B-only 分数）----------
            b_final = dict(after_a)
            for d, it in by_d.items():
                v = b_verdict.get(d)
                if v == "错误":
                    # 回退：优先用 B 给的新标签，没有就回退原标签
                    b_final[d] = b_new.get(d) or it["old"]
            s2 = score(b_final)

            # ---------- 构建 C 的输入 ----------
            c_rows = []
            for it in diffs:
                v = b_verdict.get(it["d"], "（未审）")
                bn = f"，建议改为 {b_new[it['d']]}" if it["d"] in b_new else ""
                c_rows.append(f"D{it['d']}|{it['old']}→{it['new']}|B意见={v}{bn}")
            c_payload = ("【待裁清单】共 %d 条（原标签→新标签，B 的意见）：\n%s\n\n%s\n\n%s"
                         % (len(diffs), "\n".join(c_rows), ctx, C_RULES_TRI))
            est_c = int(len(c_payload) * 0.64)
            print(f"  [RUN{run}] C 输入 {len(c_payload)} 字符 ≈ {est_c} token", flush=True)
            c_raw, uc = chat(args.model_c,
                             [{"role": "system", "content": C_SYSTEM_TRI},
                              {"role": "user", "content": c_payload}],
                             max_tokens=20000, temperature=0.0, timeout=1800,
                             tag=f"vol{vol}-{args.tag}-C-run{run}")
            (OUT / f"vol{vol}_{args.tag}_run{run}_C.txt").write_text(c_raw, encoding="utf-8")

            c_verdict: dict[int, str] = {}
            for p in pipe_rows(c_raw):
                d = int(p[0][1:])
                if d in by_d:
                    c_verdict[d] = p[1].strip()
            n_ok = sum(1 for v in c_verdict.values() if v == "成立")
            n_rej = sum(1 for v in c_verdict.values() if v == "驳回")
            n_tri = sum(1 for v in c_verdict.values() if v == "存疑")
            # 独立判断率：C 的裁决与 B 的意见不一致的比例
            n_indep = 0
            for d, v in c_verdict.items():
                bv = b_verdict.get(d)
                if bv == "正确" and v == "驳回":
                    n_indep += 1
                elif bv == "错误" and v == "成立":
                    n_indep += 1
            print(f"  [RUN{run}] C 覆盖 {len(c_verdict)}/{len(diffs)}：成立 {n_ok} 驳回 {n_rej} "
                  f"存疑 {n_tri} | 与B分歧 {n_indep}", flush=True)

            # ---------- 应用 C：成立=保留 A 的新值；驳回=回退原值；存疑=回退原值（保守）----------
            c_final = dict(after_a)
            c_fix = c_brk = 0
            for d, it in by_d.items():
                v = c_verdict.get(d)
                if v is None:
                    continue
                before = cm(after_a[d]) == cm(gold[d])     # 当前(A后)是否正确
                if v == "成立":
                    c_final[d] = it["new"]
                else:                                       # 驳回 / 存疑 → 回退
                    c_final[d] = it["old"]
                after = cm(c_final[d]) == cm(gold[d])
                if after and not before:
                    c_fix += 1
                if before and not after:
                    c_brk += 1
            s3 = score(c_final)
            print(f"  [RUN{run}] 分数  起点 {100*s0/n:.2f}% → A后 {100*s1/n:.2f}% "
                  f"→ B只审diff {100*s2/n:.2f}% → +C异构三态 {100*s3/n:.2f}% "
                  f"(C 修 {c_fix} 破 {c_brk})  [{round(time.time()-t0,0)}s]", flush=True)

            (OUT / f"vol{vol}_{args.tag}_run{run}_final.json").write_text(
                json.dumps({str(k): v for k, v in c_final.items()}, ensure_ascii=False),
                encoding="utf-8")
            (OUT / f"vol{vol}_{args.tag}_run{run}_meta.json").write_text(json.dumps({
                "vol": vol, "run": run, "n": n, "a_src": a_src.name,
                "a_lines": n_lines, "a_equiv": n_equiv, "a_diffs": len(diffs),
                "a_hit": hit_a, "a_broke": broke_a,
                "b_prompt_tokens_est": est_b, "b_prompt_tokens": ub.get("prompt_tokens"),
                "c_prompt_tokens_est": est_c, "c_prompt_tokens": uc.get("prompt_tokens"),
                "b_confusion": conf, "b_n_bad": n_bad, "b_n_good": n_good,
                "b_recall": rec, "b_fpr": fpr, "b_precision": prec,
                "b_coverage": cover,
                "c_ok": n_ok, "c_rej": n_rej, "c_unk": n_tri, "c_indep": n_indep,
                "c_fix": c_fix, "c_brk": c_brk,
                "s0": s0, "s1": s1, "s2": s2, "s3": s3,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            grand.append((vol, run, n, s0, s1, s2, s3, len(diffs), n_bad,
                          conf["TP"], conf["FP"], conf["FN"], conf["TN"], conf["UNK"],
                          n_good))

    if args.dry or not grand:
        return

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 78)
    print(f"{'vol':>4}{'run':>5}{'n':>6}{'起点':>9}{'A后':>9}{'B只审diff':>11}{'+C异构':>9}"
          f"{'A改动':>7}{'真坏':>6}{'召回':>8}{'误驳':>8}")
    for (v, r, n, s0, s1, s2, s3, nd, nbad, tp, fp, fn, tn, unk, ngood) in grand:
        rec = tp / nbad if nbad else float("nan")
        fpr = fp / (fp + tn) if (fp + tn) else float("nan")
        print(f"{v:>4}{r:>5}{n:>6}{100*s0/n:>8.2f}%{100*s1/n:>8.2f}%{100*s2/n:>10.2f}%"
              f"{100*s3/n:>8.2f}%{nd:>7}{nbad:>6}{rec:>7.1%}{fpr:>7.1%}")

    tn_ = sum(g[2] for g in grand)
    for idx, name in ((3, "起点"), (4, "A后"), (5, "B只审diff"), (6, "+C异构三态")):
        w = sum(g[idx] for g in grand) / tn_
        eq = sum(100 * g[idx] / g[2] for g in grand) / len(grand)
        print(f"{name:16s} 加权 {100*w:.2f}%  等权 {eq:.2f}%")
    # 极差（按卷）
    print("\n按卷极差：")
    for v in args.vols:
        rows = [g for g in grand if g[0] == v]
        if len(rows) < 2:
            print(f"  vol{v}: 只有 1 轮，无极差")
            continue
        c2 = [100 * g[5] / g[2] for g in rows]
        c3 = [100 * g[6] / g[2] for g in rows]
        print(f"  vol{v}: B只审diff {min(c2):.2f}~{max(c2):.2f}（极差 {max(c2)-min(c2):.2f}pp）"
              f" | +C {min(c3):.2f}~{max(c3):.2f}（极差 {max(c3)-min(c3):.2f}pp）")
    tot3 = [100 * sum(g[6] for g in grand if g[1] == r) /
            sum(g[2] for g in grand if g[1] == r) for r in args.runs
            if any(g[1] == r for g in grand)]
    if len(tot3) > 1:
        print(f"  加权合计：{min(tot3):.2f}~{max(tot3):.2f}（极差 {max(tot3)-min(tot3):.2f}pp）")
    allp = sum(g[10] for g in grand)
    alln = sum(g[8] for g in grand)
    allfp = sum(g[11] for g in grand)
    allgood = sum(g[14] for g in grand)
    print(f"\nB 汇总：真坏 {alln} 条，检出 {allp}（召回 {allp/max(alln,1):.1%}）；"
          f"真好 {allgood} 条，误驳 {allfp}（{allfp/max(allgood,1):.1%}）")


if __name__ == "__main__":
    main()
