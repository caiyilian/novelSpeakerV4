"""Stage B: small-window adjudication with a **per-row candidate pantry**.

Division of labour (the design the user proposed):
  * Stage A (huge context)  -> whole-volume cast list: who exists, where they
    first appear, which line ranges they inhabit.  It is a *surveyor*.
  * Stage B (small window)  -> per-row judgement, but the candidate list is no
    longer the whole cast: it is built from the row's own neighbourhood
    (cast members whose scene ranges cover this line, plus anyone named inside
    ±20 lines, plus the baseline answer).  A judge, not a surveyor.

This fixes the two measured failure modes at once:
  - whole-book pass over-corrects because every name in the book looks available;
  - windowed pass cannot resolve names that appear only later.

Usage:
  python swarm_pantry.py --volume 4 --tag pan1
"""
from __future__ import annotations

import argparse
import json
import pathlib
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

SYSTEM = ("你是小说对话标注的终审员。每条引语给你一小段原文和一个候选名单，"
          "你只能在名单里选。只输出规定格式，不解释。")

RULES = """
【候选名单的含义】名单里的人**都在这一段附近出现过**。名单外的人不可能是说话人。

【判定】
1. 看这条引语**紧邻**的叙述：谁说了话、谁做了动作、谁在问谁。
2. 引语前一句若是 A 说的，这一句通常不是 A（除非原文明写同一人连说）。
3. 若引语不是任何人当场说的（拟声、被谈论的词句、纯环境声、未出口的话），
   选 `无人称引语`（它已在名单里）。
4. 必须给证据行号；该行须含你选的说话人，或紧邻的代词。

【输出格式】每条一行：D编号|说话人|L行号
必须覆盖清单里的每一条。不要表头、不要解释。
"""


def cast_by_line(cast: dict) -> list[tuple[int, int, str]]:
    rows = []
    for c in cast.get("characters", []):
        for span in c.get("scenes") or []:
            if isinstance(span, list) and len(span) == 2:
                rows.append((int(span[0]), int(span[1]), c["canonical"]))
    return rows


def forms_of(canonical: str, registry: dict, cast: dict) -> list[str]:
    out = {canonical}
    for c in registry.get("characters", []):
        if c["canonical"] == canonical:
            out.update(c.get("unique_aliases") or [])
    for c in cast.get("characters", []):
        if c["canonical"] == canonical:
            out.update(c.get("aliases") or [])
    return [f for f in out if f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="pan1")
    ap.add_argument("--models", nargs="+",
                    default=["sensenova-6.9-flash", "deepseek-flash"])
    ap.add_argument("--radius", type=int, default=30)
    ap.add_argument("--block", type=int, default=25, help="每请求判定条数上限")
    ap.add_argument("--max-output", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cands", type=int, default=6)
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    by_id = {r["d"]: r for r in recs}
    registry = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    cast = json.loads((WORK / f"vol{vol}" / "cast_wholebook.json").read_text(encoding="utf-8"))
    spans = cast_by_line(cast)
    gold = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[r["d"]] = r["final"]
    disputed = json.loads((WORK / "swarm" / f"vol{vol}_disputed.json").read_text(
        encoding="utf-8"))
    targets = sorted(int(d) for d in disputed)

    def pantry(d: int) -> list[str]:
        ln = by_id[d]["line"]
        lo, hi = max(1, ln - args.radius), min(len(lines), ln + args.radius)
        window = "\n".join(lines[k - 1] for k in range(lo, hi + 1))
        cands: list[str] = []
        for c in cast.get("characters", []):
            can = c["canonical"]
            if any(s <= ln <= e for s, e, cc in spans if cc == can):
                cands.append(can)
                continue
            if any(f in window for f in forms_of(can, registry, cast) if len(f) >= 2):
                cands.append(can)
        base = disputed[str(d)]["label"]
        base = resolve_label(base, registry) or base
        if base not in cands:
            cands.insert(0, base)
        cands.append("无人称引语")
        # 去重并截断
        seen, out = set(), []
        for c in cands:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:args.max_cands] + (["无人称引语"] if "无人称引语" not in out else [])

    pantries = {d: pantry(d) for d in targets}
    cov = sum(1 for d in targets
              if (resolve_label(gold[d], registry) or gold[d]) in pantries[d])
    print(f"vol{vol}: 目标 {len(targets)} 条，候选名单包含正确答案的 {cov} 条 "
          f"({100*cov/len(targets):.1f}%)")

    # 分块（按行号连续）
    jobs, cur = [], []
    for d in targets:
        if cur and (by_id[d]["line"] - by_id[cur[-1]]["line"] > args.radius
                    or len(cur) >= args.block):
            jobs.append(cur)
            cur = []
        cur.append(d)
    if cur:
        jobs.append(cur)

    def run_block(ds: list[int]) -> dict:
        lo = max(1, by_id[ds[0]]["line"] - args.radius)
        hi = min(len(lines), by_id[ds[-1]]["line"] + args.radius)
        text = "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))
        listing = "\n".join(
            f"D{d}: {by_id[d]['quote']}   ［候选：{'、'.join(pantries[d])}］" for d in ds)
        payload = f"【待判定引语与各自候选】\n{listing}\n\n【原文】\n{text}\n{RULES}"
        out = {}
        for model in args.models:
            try:
                content, usage = chat(model,
                                      [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": payload}],
                                      max_tokens=args.max_output, temperature=0.0,
                                      timeout=900, tag=f"vol{vol}-pantry-{model}-{ds[0]}")
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] {model} block{ds[0]}: {type(exc).__name__}", flush=True)
                continue
            got = {}
            for parts in parse_pipe_lines(content, min_fields=2):
                if not parts[0].upper().startswith("D"):
                    continue
                try:
                    d = int(parts[0][1:])
                except ValueError:
                    continue
                got[d] = parts[1].strip()
            for d, lab in got.items():
                if d in set(ds):
                    out.setdefault(d, []).append((model, lab))
        return out

    collected: dict = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(run_block, jobs):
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
                     "pantry": pantries[d],
                     "ok_winner": winner == gc,
                     "ok_base": (resolve_label(base, registry) or base) == gc})
    out_path = WORK / "swarm" / f"vol{vol}_{args.tag}.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    fix = sum(1 for r in rows if not r["ok_base"] and r["ok_winner"])
    brk = sum(1 for r in rows if r["ok_base"] and not r["ok_winner"])
    print(f"vol{vol} {args.tag}: 基线 {sum(r['ok_base'] for r in rows)}/{len(rows)} | "
          f"候选名单版 {sum(r['ok_winner'] for r in rows)}/{len(rows)} | "
          f"修正 +{fix} 破坏 -{brk}")


if __name__ == "__main__":
    main()
