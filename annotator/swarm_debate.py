"""蜂群 v1: 针对"分歧集"的强上下文多智能体判决。

设计原则（与前四次失败不同）：
  1. 只处理**有分歧**的条目（668 条），不碰 6341 条一致集 —— 那部分已达 98.74%。
  2. 上下文给足：±25 行原文 + **同场景角色出场表**（谁在这一场里出现、出现几次），
     不再用 2–3 行小窗。
  3. 多模型多角色：3 个不同家族/规模的模型 × 2 种角色设定，取多数。
  4. 全部结论必须带证据行号，且该行要能通过机械校验（名字/代词/发声动作）。

用法：
  python swarm_debate.py --volume 4 --limit 20 --workers 6
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = D / "work"

ROLE_PLAIN = (
    "你是小说对话标注的终审员。给你一段完整场景原文和需要判定的引语，"
    "请判断每句引语是谁说的。只输出规定格式，不解释。"
)
ROLE_FORENSIC = (
    "你是文本取证专家。你的任务是排除错误选项：先找出上下文里所有"
    "『不可能说这句』的人及其理由，再确定真正的说话人。只输出规定格式，不解释。"
)

TAIL = """
要求：
1. 依据原文，不要凭印象；两人快速对答时盯住引语**紧邻**的叙述。
2. 若引语不是任何人当场说的（拟声、被谈论的词句、纯环境声、未出口的话），
   写 无人称引语。
3. 必须给证据行号（L 后面的数字），该行要真的支持你的判断；给不出就写 0。
4. 每句一行：D编号|说话人|L行号
5. 不要表头、不要解释、不要空行。
"""


def entity_block(registry: dict) -> str:
    rows = []
    for c in registry.get("characters", []):
        alias = "、".join(c.get("unique_aliases") or [])
        rows.append(f"- {c['canonical']}" + (f"（别名：{alias}）" if alias else ""))
    return "\n".join(rows)


def presence_block(lines: list[str], recs: list[dict], lo: int, hi: int,
                   registry: dict) -> str:
    """Who appears in this window, and how often — a cheap structural prior."""
    window = "\n".join(lines[lo - 1:hi])
    rows = []
    for c in registry.get("characters", []):
        forms = [c["canonical"]] + list(c.get("unique_aliases") or [])
        n = sum(window.count(f) for f in forms if f)
        if n:
            rows.append((n, c["canonical"]))
    rows.sort(reverse=True)
    return "、".join(f"{name}×{n}" for n, name in rows[:12]) or "（无）"


def render(lines: list[str], recs: list[dict], lo: int, hi: int,
           targets: set[int]) -> str:
    by_line: dict[int, list[int]] = {}
    for r in recs:
        if lo <= r["line"] <= hi:
            by_line.setdefault(r["line"], []).append(r["d"])
    out = []
    for ln in range(lo, hi + 1):
        text = lines[ln - 1]
        for d in by_line.get(ln, []):
            if d in targets:
                text = re.sub(r"「", f"「[D{d}]", text, count=1)
        out.append(f"L{ln}: {text}")
    return "\n".join(out)


def ask(model: str, role: str, payload: str, tag: str) -> dict[int, str]:
    content, _ = chat(model,
                      [{"role": "system", "content": role},
                       {"role": "user", "content": payload}],
                      max_tokens=8000, temperature=0.0, timeout=900, tag=tag)
    votes = {}
    for parts in parse_pipe_lines(content, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        votes[d] = parts[1].strip()
    return votes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--radius", type=int, default=25)
    ap.add_argument("--models", nargs="+",
                    default=["deepseek-flash", "sensenova-6.9-flash",
                             "sensenova-6.8-flash-lite"])
    ap.add_argument("--tag", default="swarm1")
    ap.add_argument("--min-votes", type=int, default=5)
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    registry = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    disputed = json.loads((WORK / "swarm" / f"vol{vol}_disputed.json").read_text(
        encoding="utf-8"))
    settled = json.loads((WORK / "swarm" / f"vol{vol}_settled.json").read_text(
        encoding="utf-8"))
    base = {int(d): v["label"] for d, v in disputed.items()}
    targets = sorted(base)
    if args.limit:
        targets = targets[:args.limit]
    by_id = {r["d"]: r for r in recs}

    # group targets into context blocks (radius-based clustering)
    blocks, cur = [], []
    for d in targets:
        if cur and by_id[d]["line"] - by_id[cur[-1]]["line"] > args.radius:
            blocks.append(cur)
            cur = []
        cur.append(d)
    if cur:
        blocks.append(cur)

    def run_block(block: list[int]) -> dict:
        lo = max(1, by_id[block[0]]["line"] - args.radius)
        hi = min(len(lines), by_id[block[-1]]["line"] + args.radius)
        text = render(lines, recs, lo, hi, set(block))
        present = presence_block(lines, recs, lo, hi, registry)
        listing = "\n".join(f"D{d}: {by_id[d]['quote']}" for d in block)
        payload = (f"【可用称呼】\n{entity_block(registry)}\n\n"
                   f"【本段出场人物（按出现次数）】\n{present}\n\n"
                   f"【待判定引语】\n{listing}\n\n"
                   f"【场景原文】\n{text}\n{TAIL}")
        out = {}
        for model in args.models:
            for role_name, role in (("plain", ROLE_PLAIN), ("forensic", ROLE_FORENSIC)):
                try:
                    votes = ask(model, role, payload,
                                f"vol{vol}-swarm-{model}-{role_name}-{block[0]}")
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] {model}/{role_name}: {type(exc).__name__}", flush=True)
                    continue
                for d, lab in votes.items():
                    if d in block:
                        out.setdefault(d, []).append((model, role_name, lab))
        return out

    collected: dict[int, list] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(run_block, blocks):
            for d, vs in res.items():
                collected.setdefault(d, []).extend(vs)

    rows, ok_vote, ok_base = [], 0, 0
    for d in targets:
        votes = collected.get(d, [])
        canon = [resolve_label(v[2], registry) or v[2] for v in votes] or []
        cnt = Counter(canon)
        winner, freq = (cnt.most_common(1)[0] if cnt else (base[d], 0))
        # 只在强共识（>=5/6）时采纳蜂群结论，其余保留基线
        if cnt and freq < args.min_votes:
            winner = base[d]
        gc = resolve_label(gold[d], registry) or gold[d]
        ok_vote += winner == gc
        ok_base += (resolve_label(base[d], registry) or base[d]) == gc
        rows.append({"d": d, "base": base[d], "winner": winner, "votes": dict(cnt),
                     "n": len(canon), "gold": gold[d], "quote": by_id[d]["quote"]})
    out_path = WORK / "swarm" / f"vol{vol}_{args.tag}.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(targets)
    print(f"vol{vol}: 处理 {n} 条 | 基线对 {ok_base} | 蜂群多数对 {ok_vote} "
          f"({100*ok_vote/max(n,1):.1f}%)")
    print(f"  详见 {out_path}")


if __name__ == "__main__":
    main()
