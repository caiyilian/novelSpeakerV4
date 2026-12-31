"""Swarm v3: 章节级通读 + 参与者约束（照搬文献的两个有效要素）。

依据 2027-01 的文献调研（见 docs/调研_说话人归属SOTA_2027-01.md）：
  * Llama-3 章节级 CoT 归属（NAACL 2025）比单条+局部上下文高 9–12 点；
  * SPC（EMNLP 2023 Findings）指出"自由生成"远差于"在候选集上做判定"；
  * RKGC（ESWA 2025）证明"角色关系图修正候选概率"有效；
  * PersonaEval（COLM 2025）指出 LLM 的系统性偏差：忽略"谁是本场参与者"，
    过度依赖"说话风格像谁"。人类 90.8% vs 最好模型 68.8%。

因此这里把"参与者约束"显式塞给模型：先让它列出本章的出場人物与每个人在本章的
台词数（结构信息），再判本批引语，并要求"若被告不在场则不能是他"。

一次请求 = 一整章（约 10–40K token），符合 TPM 富余 / RPM 紧张的用法。

用法：
  python swarm_chapter.py --volume 4 --tag ch1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = D / "work"
HEAD_RE = re.compile(r"^(第.{1,12}[章节幕卷部]|序章|终章|尾声|后记|幕间)")


SYSTEM = (
    "你是小说对话标注的终审员。你会拿到小说的**一整章**原文，以及本章中需要判定的"
    "引语清单。请先通读全章，再逐条判定。只输出规定格式，不解释。"
)

RULES = """
【第一步：先在心里建立本章的出场人物表】
读完全章后，你会知道这一章有哪些人出现、谁在跟谁说话。
判定每条引语前，先问两个问题：
  (a) 这句引语所在的那一小段里，有谁在场？
  (b) 谁刚刚说完话、谁接下来要回话？（相邻两句通常不是同一个人，除非原文明确写了同一人连说）
**不在场的人不可能是说话人。**

【第二步：判定】
1. 依据原文，尤其是引语紧邻的叙述（谁说、谁问、谁做了什么动作）。
2. 若引语不是任何人当场说的话，写 无人称引语：
   - 纯环境声、动物声、物体声、拟声词（如「咚」「唰」）；
   - 被当作语言材料谈论的词句（原文有「这句」「两个字」「这个称呼」「所谓」「形容」「名为」等）；
   - 叙述者给神态/姿态配的字幕式引号（「一副『X』的表情」若主体明确则归该主体）；
   - 角色没有真正说出口的话（原文写「没说」「不确定他打不打算说」）。
3. 标签优先用「可用称呼」里的规范称呼；没有对应实体时用原文出现的职业/身份。
4. 部分引语说话人从本章看不出来，需要后文才揭示——若本章内无证据，仍按本章可见信息判断。

【输出格式】每条一行：D编号|说话人
必须覆盖清单里的**每一条**。不要表头、不要解释、不要空行。
"""


def entity_block(registry: dict) -> str:
    rows = []
    for c in registry.get("characters", []):
        alias = "、".join(c.get("unique_aliases") or [])
        rows.append(f"- {c['canonical']}" + (f"（别名：{alias}）" if alias else ""))
    return "\n".join(rows)


def chapters(lines: list[str]) -> list[tuple[int, int]]:
    starts = [i + 1 for i, line in enumerate(lines) if HEAD_RE.match(line.strip())]
    if not starts or starts[0] != 1:
        starts = [1] + starts
    # dedupe consecutive (vertical-text headings repeat)
    uniq = []
    for s in starts:
        if not uniq or s - uniq[-1] > 3:
            uniq.append(s)
    out = []
    for i, s in enumerate(uniq):
        e = (uniq[i + 1] - 1) if i + 1 < len(uniq) else len(lines)
        out.append((s, e))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="ch1")
    ap.add_argument("--models", nargs="+",
                    default=["sensenova-6.9-flash", "deepseek-flash"])
    ap.add_argument("--max-output", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--all-rows", action="store_true",
                    help="判全部引语（默认只判分歧集）")
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    by_id = {r["d"]: r for r in recs}
    registry = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    disputed = json.loads((WORK / "swarm" / f"vol{vol}_disputed.json").read_text(
        encoding="utf-8"))
    if args.all_rows:
        targets = sorted(d for d in gold)
    else:
        targets = sorted(int(d) for d in disputed)

    chaps = chapters(lines)
    # 把目标引语分到章
    per_chap: dict[tuple[int, int], list[int]] = {c: [] for c in chaps}
    for d in targets:
        ln = by_id[d]["line"]
        for c in chaps:
            if c[0] <= ln <= c[1]:
                per_chap[c].append(d)
                break
    jobs = [(c, ds) for c, ds in per_chap.items() if ds]
    print(f"vol{vol}: {len(chaps)} 章，{len(jobs)} 章含目标引语，共 {len(targets)} 条")

    def run_chapter(job):
        (lo, hi), ds = job
        text = "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))
        listing = "\n".join(f"D{d}: {by_id[d]['quote']}" for d in ds)
        payload = (f"【可用称呼】\n{entity_block(registry)}\n\n"
                   f"【本章待判定引语】共 {len(ds)} 条\n{listing}\n\n"
                   f"【本章原文】\n{text}\n{RULES}")
        out = {}
        for model in args.models:
            t0 = time.time()
            try:
                content, usage = chat(model,
                                      [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": payload}],
                                      max_tokens=args.max_output, temperature=0.0,
                                      timeout=3600, tag=f"vol{vol}-chapter-{model}-{lo}")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {model} ch{lo}: {type(exc).__name__}", flush=True)
                continue
            votes = {}
            for parts in parse_pipe_lines(content, min_fields=2):
                if not parts[0].upper().startswith("D"):
                    continue
                try:
                    d = int(parts[0][1:])
                except ValueError:
                    continue
                votes[d] = parts[1].strip()
            out.setdefault("__meta__", []).append(
                {"model": model, "chapter": lo, "rows": len(ds), "got": len(votes),
                 "prompt": usage.get("prompt_tokens"),
                 "completion": usage.get("completion_tokens"),
                 "finish": usage.get("_finish_reason"), "sec": round(time.time() - t0, 1)})
            for d, lab in votes.items():
                if d in set(ds):
                    out.setdefault(d, []).append((model, lab))
        return out

    collected: dict = {}
    meta = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(run_chapter, jobs):
            meta.extend(res.get("__meta__", []))
            for d, vs in res.items():
                if d == "__meta__":
                    continue
                collected.setdefault(d, []).extend(vs)

    for m in meta:
        print(f"  ch{m['chapter']:>5} {m['model']:<22} {m['got']}/{m['rows']} 条  "
              f"prompt={m['prompt']} completion={m['completion']} "
              f"finish={m['finish']} {m['sec']}s")

    rows = []
    for d in targets:
        votes = collected.get(d, [])
        canon = [resolve_label(v[1], registry) or v[1] for v in votes]
        cnt = Counter(canon)
        winner, freq = (cnt.most_common(1)[0] if cnt else ("", 0))
        gc = resolve_label(gold[d], registry) or gold[d]
        base = disputed.get(str(d), {}).get("label", gold[d])
        rows.append({"d": d, "base": base, "winner": winner, "votes": dict(cnt),
                     "n": len(canon), "gold": gold[d], "quote": by_id[d]["quote"],
                     "raw": [v[1] for v in votes],
                     "ok_winner": winner == gc,
                     "ok_base": (resolve_label(base, registry) or base) == gc})
    out_path = WORK / "swarm" / f"vol{vol}_{args.tag}.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(rows)
    print(f"vol{vol} {args.tag}: {n} 条 | 基线对 {sum(r['ok_base'] for r in rows)} | "
          f"章节蜂群对 {sum(r['ok_winner'] for r in rows)} → {out_path}")


if __name__ == "__main__":
    main()
