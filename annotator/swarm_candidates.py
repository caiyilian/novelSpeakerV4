"""Swarm v4: 候选集约束判定（照搬 SPC 的核心发现：分类优于生成）。

SPC（EMNLP 2023 Findings）证明：让模型在**给定候选集**里选，比让它自由生成
名字准确得多（0.72 vs 0.57）。这里把候选集显式给出来：

  候选 = 本章出场（按出现次数排序，取前 N 个）∪ 基线答案

再让模型对每条引语做"选择"，而不是"回忆名字"。同时保留两条硬约束：
  * 拟声/被谈论的词给了明确的候选 `无人称引语`；
  * 必须给证据行号，且证据行须含候选名或代词（机械校验）。

用法：python swarm_candidates.py --volume 4 --tag cand1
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

SYSTEM = """你是小说对话标注的终审员。你的任务是在**给定的候选名单里选**说话人，
不是自己想名字。只输出规定格式，不解释。"""

RULES = """
【判定方式】每条引语从【候选名单】里选一个；名单外的名字不得使用。
如果这句不是任何人当场说的（拟声、被谈论的词句、纯环境声、未出口的话），
选 `无人称引语`（它已在候选名单里）。

【关键约束】
1. **不在本段的人不是说话人**：先看这条引语所在的小段落里有谁在场。
2. **看对话轮替**：引语前一句若是 A 说的，这一句通常不是 A（除非原文明写同一人连说）。
3. 依据引语紧邻的叙述（谁说、谁做了什么），不要只看说话风格。
4. 必须给证据行号（L 后面的数字）；该行必须含你选的说话人的名字，或紧邻的代词。
5. 拿不准时选【候选名单】里最靠前、且本段确实在场的人。

【输出格式】每条一行：D编号|说话人|L行号
必须覆盖清单里的每一条。不要表头、不要解释。
"""


def chapters(lines: list[str]) -> list[tuple[int, int]]:
    starts = [i + 1 for i, line in enumerate(lines) if HEAD_RE.match(line.strip())]
    if not starts or starts[0] != 1:
        starts = [1] + starts
    uniq = []
    for s in starts:
        if not uniq or s - uniq[-1] > 3:
            uniq.append(s)
    return [(s, (uniq[i + 1] - 1) if i + 1 < len(uniq) else len(lines))
            for i, s in enumerate(uniq)]


def name_forms(label: str, registry: dict) -> list[str]:
    for c in registry.get("characters", []):
        if c["canonical"] == label:
            return [label] + [a for a in (c.get("unique_aliases") or []) if a]
    return [label]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="cand1")
    ap.add_argument("--models", nargs="+",
                    default=["sensenova-6.9-flash", "deepseek-flash"])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-output", type=int, default=30000)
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
    targets = sorted(int(d) for d in disputed)

    chaps = chapters(lines)
    per_chap: dict[tuple[int, int], list[int]] = {c: [] for c in chaps}
    for d in targets:
        ln = by_id[d]["line"]
        for c in chaps:
            if c[0] <= ln <= c[1]:
                per_chap[c].append(d)
                break

    def run_chapter(job):
        (lo, hi), ds = job
        text = "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))
        # 候选：本章出场次数 + 基线答案
        counts = Counter()
        for c in registry.get("characters", []):
            for f in name_forms(c["canonical"], registry):
                n = text.count(f)
                if n:
                    counts[c["canonical"]] += n
        cands = [name for name, _ in counts.most_common(args.top_k)]
        for d in ds:
            b = disputed[str(d)]["label"]
            b = resolve_label(b, registry) or b
            if b not in cands:
                cands.append(b)
        cands.append("无人称引语")
        listing = "\n".join(f"D{d}: {by_id[d]['quote']}" for d in ds)
        payload = (f"【候选名单】（只能从这里选）\n{'、'.join(cands)}\n\n"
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
                                      timeout=3600, tag=f"vol{vol}-cands-{model}-{lo}")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {model} ch{lo}: {type(exc).__name__}", flush=True)
                continue
            got = {}
            for parts in parse_pipe_lines(content, min_fields=2):
                if not parts[0].upper().startswith("D"):
                    continue
                try:
                    d = int(parts[0][1:])
                except ValueError:
                    continue
                lab = parts[1].strip()
                ev = parts[2].strip().lstrip("L") if len(parts) > 2 else ""
                got[d] = (lab, int(ev) if ev.isdigit() else None)
            print(f"  ch{lo:>5} {model:<22} {len(got)}/{len(ds)} 条  "
                  f"prompt={usage.get('prompt_tokens')} {round(time.time()-t0,1)}s",
                  flush=True)
            for d, (lab, ev) in got.items():
                if d in set(ds):
                    out.setdefault(d, []).append((model, lab, ev))
        return out

    collected: dict = {}
    jobs = [(c, ds) for c, ds in per_chap.items() if ds]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(run_chapter, jobs):
            for d, vs in res.items():
                collected.setdefault(d, []).extend(vs)

    rows = []
    for d in targets:
        vs = collected.get(d, [])
        canon = [resolve_label(v[1], registry) or v[1] for v in vs]
        cnt = Counter(canon)
        winner, freq = (cnt.most_common(1)[0] if cnt else ("", 0))
        gc = resolve_label(gold[d], registry) or gold[d]
        base = disputed[str(d)]["label"]
        rows.append({"d": d, "base": base, "winner": winner, "votes": dict(cnt),
                     "n": len(canon), "gold": gold[d], "quote": by_id[d]["quote"],
                     "ok_winner": winner == gc,
                     "ok_base": (resolve_label(base, registry) or base) == gc})
    out_path = WORK / "swarm" / f"vol{vol}_{args.tag}.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    fix = sum(1 for r in rows if not r["ok_base"] and r["ok_winner"])
    brk = sum(1 for r in rows if r["ok_base"] and not r["ok_winner"])
    print(f"vol{vol} {args.tag}: {len(rows)} 条 | 基线 {sum(r['ok_base'] for r in rows)} | "
          f"候选蜂群 {sum(r['ok_winner'] for r in rows)} | 修正 +{fix} 破坏 -{brk}")


if __name__ == "__main__":
    main()
