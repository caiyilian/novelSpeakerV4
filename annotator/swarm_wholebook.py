"""Whole-volume swarm pass: one request per (agent, volume).

Measured facts (2026-12-31, real API usage):
  whole vol2 = 111,585 prompt tokens; 1M context holds 9.4 volumes;
  prefill of 111K tokens took 6.2 s.

So the cheap strategy for a TPM-rich / RPM-poor pool is: **few, huge requests**.
Each agent reads the ENTIRE volume and labels every quote it is asked about,
which removes the window limit that made delayed coreference unsolvable.

Only rows in the disputed set are requested (the settled 6341 rows are already
98.7% correct), but the model sees the whole book.

Usage:
  python swarm_wholebook.py --volume 4 --tag wb1
  python swarm_wholebook.py --volume 4 --tag wb1 --models sensenova-6.9-flash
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

SYSTEM = (
    "你是小说对话标注的终审员。你会拿到一整卷小说的全文，以及一小批需要你判定的引语编号。"
    "请通读全文后逐条判定。只输出规定格式，不解释。"
)

RULES = """
【任务】下面给出整卷原文（行首 L数字 是原书行号），以及需要判定的引语清单。
请为清单里的**每一条**给出说话人。

【判定规则】
1. 依据全文语境判断，尤其是该引语前后紧邻的叙述（谁说、谁问、谁做了什么）。
2. 若引语不是任何人当场说的话，写 无人称引语：
   - 纯环境声、动物声、物体声、拟声词（如「咚」「唰」）；
   - 被当作语言材料谈论的词句（原文出现「这句」「两个字」「这个称呼」「所谓」「形容」
     「名为」等标记时）；
   - 叙述者给神态/姿态配的字幕式引号；
   - 角色没有真正说出口的话（原文写「没有说」「不确定他打不打算说」之类）。
   注意：「一副『X』的表情」「仿佛在说『X』」若上下文有明确主体，应归该主体。
3. 标签优先用「可用称呼」里的规范称呼；没有对应实体时用原文出现的职业/身份。
4. 人物身份的揭示可能出现在引语之前很远的段落，请通读全文再决定，不要只看就近几句。
5. 引语清单可能很长，**必须全部输出**，不要省略。

【输出格式】每条一行：D编号|说话人
不要表头、不要解释、不要空行、不要重复编号。
"""


def entity_block(registry: dict) -> str:
    rows = []
    for c in registry.get("characters", []):
        alias = "、".join(c.get("unique_aliases") or [])
        rows.append(f"- {c['canonical']}" + (f"（别名：{alias}）" if alias else ""))
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="wb1")
    ap.add_argument("--models", nargs="+",
                    default=["sensenova-6.9-flash", "deepseek-flash"])
    ap.add_argument("--max-output", type=int, default=40000)
    ap.add_argument("--limit", type=int, default=0, help="仅测试前 N 条分歧行")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    by_id = {r["d"]: r for r in recs}
    registry = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    disputed = json.loads((WORK / "swarm" / f"vol{vol}_disputed.json").read_text(
        encoding="utf-8"))
    targets = sorted(int(d) for d in disputed)
    if args.limit:
        targets = targets[:args.limit]

    whole = "\n".join(f"L{k}: {lines[k-1]}" for k in range(1, len(lines) + 1))
    listing = "\n".join(f"D{d}: {by_id[d]['quote']}" for d in targets)
    payload = (f"【可用称呼】\n{entity_block(registry)}\n\n"
               f"【待判定引语清单】共 {len(targets)} 条\n{listing}\n\n"
               f"【整卷原文】\n{whole}\n{RULES}")
    print(f"vol{vol}: 目标 {len(targets)} 条，原文 {len(lines)} 行，"
          f"payload ≈ {len(payload)//2//1000}K tokens")

    def ask(model: str) -> tuple[str, dict]:
        t0 = time.time()
        content, usage = chat(model,
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": payload}],
                              max_tokens=args.max_output, temperature=0.0,
                              timeout=3600, tag=f"vol{vol}-wholebook-{model}")
        print(f"  {model}: {round(time.time()-t0,1)}s, "
              f"prompt={usage.get('prompt_tokens')}, "
              f"completion={usage.get('completion_tokens')}, "
              f"finish={usage.get('_finish_reason')}", flush=True)
        votes = {}
        for parts in parse_pipe_lines(content, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            try:
                d = int(parts[0][1:])
            except ValueError:
                continue
            votes[d] = parts[1].strip()
        (WORK / "swarm").mkdir(parents=True, exist_ok=True)
        (WORK / "swarm" / f"vol{vol}_{args.tag}_{model}.txt").write_text(
            content, encoding="utf-8")
        return model, votes

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for model, votes in pool.map(ask, args.models):
            results[model] = votes

    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]

    rows = []
    for d in targets:
        labels = [results[m].get(d) for m in args.models]
        canon = [resolve_label(x, registry) or x for x in labels if x]
        cnt = Counter(canon)
        winner, freq = (cnt.most_common(1)[0] if cnt else ("", 0))
        # 只在两个以上智能体一致时采纳；否则保留基线（大上下文会诱发过度改写）
        if cnt and freq < min(2, len(args.models)):
            winner = base
        gc = resolve_label(gold[d], registry) or gold[d]
        base = disputed[str(d)]["label"]
        rows.append({
            "d": d, "base": base, "winner": winner, "votes": dict(cnt),
            "n": len(canon), "gold": gold[d], "quote": by_id[d]["quote"],
            "raw": labels,
            "ok_winner": winner == gc,
            "ok_base": (resolve_label(base, registry) or base) == gc,
        })
    out = WORK / "swarm" / f"vol{vol}_{args.tag}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(rows)
    print(f"vol{vol} {args.tag}: 基线对 {sum(r['ok_base'] for r in rows)}/{n} | "
          f"整卷蜂群对 {sum(r['ok_winner'] for r in rows)}/{n} | → {out}")


if __name__ == "__main__":
    main()
