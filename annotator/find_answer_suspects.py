"""找出"所有方法都判错"的行，检查是不是**答案本身标错了**。

背景：v2 答案经过三轮清洗（改动层全检 + 未改动层抽样），但抽样残余上界仍有 0.2%，
约 14 条。而"所有独立方法都给出同一个非答案结论"的行，正是答案可能出错的最高嫌疑区：
  - 8 个全卷跑批 + 3 套蜂群若一致指向同一个标签，而答案不同，很可能是答案错了。

本脚本把这些行挑出来，附原文上下文，供逐条复核。

输出：work/answer_suspects.md + work/answer_suspects.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"
RUNS = ["final", "arb3", "contfull", "evledger", "scene", "ref", "arb5", "npfix"]
SWARMS = ["swarm2", "cand1", "pan1"]


def load(tag: str, vol: int) -> dict[int, str]:
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    threshold = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    blocks, records = [], []
    for vol in range(1, 6):
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
        gold = {}
        for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                gold[r["d"]] = r["final"]
        lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
        recs = {r["d"]: r for r in build_records(vol)}

        preds = {t: load(t, vol) for t in RUNS}
        swarm = {}
        for t in SWARMS:
            p = WORK / "swarm" / f"vol{vol}_{t}.json"
            if p.exists():
                swarm[t] = {r["d"]: r["winner"] for r in json.loads(
                    p.read_text(encoding="utf-8"))}

        suspects = []
        for d in sorted(gold):
            g = resolve_label(gold[d], reg) or gold[d]
            votes = []
            for t, pr in preds.items():
                if pr.get(d):
                    votes.append(resolve_label(pr[d], reg) or pr[d])
            for t, pr in swarm.items():
                if pr.get(d):
                    votes.append(resolve_label(pr[d], reg) or pr[d])
            if len(votes) < threshold:
                continue
            cnt = Counter(votes)
            top, n = cnt.most_common(1)[0]
            if top != g and n >= threshold and n / len(votes) >= 0.8:
                suspects.append((d, gold[d], top, n, len(votes)))
        if not suspects:
            continue
        records.extend({"vol": vol, "d": d, "answer": a, "consensus": c,
                        "n": n, "total": t} for d, a, c, n, t in suspects)
        blocks.append(f"\n## 第 {vol} 卷（{len(suspects)} 条）\n")
        for d, a, c, n, t in suspects:
            r = recs[d]
            ln = r["line"]
            blocks.append(f"\n### vol{vol} D{d} · 第 {ln} 行  *（{n}/{t} 个方法说是 `{c}`）*\n")
            blocks.append(f"- 引语：{r['quote']}")
            blocks.append(f"- 答案：`{a}`　共识：`{c}`")
            blocks.append("")
            for k in range(max(1, ln - 4), min(len(lines), ln + 4) + 1):
                mark = "**>>**" if k == ln else ""
                blocks.append(f"    {mark} L{k}: {lines[k-1]}")
    header = [
        "# 疑似答案标注错误清单",
        "",
        f"> 判定条件：≥ {threshold} 个独立方法给出同一标签，且 ≥80% 的方法都指向它，但答案不同。",
        f"> 合计 {len(records)} 条。答案 v2 由三轮清洗产出，抽样残余上界约 0.2%（≈14 条），",
        "> 这份清单是「最可能是答案错」的那一撮，需逐条人工判断。",
    ]
    out = WORK / "answer_suspects.md"
    out.write_text("\n".join(header) + "\n".join(blocks) + "\n", encoding="utf-8")
    (WORK / "answer_suspects.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"疑似答案错误 {len(records)} 条 → {out}")
    for r in records[:20]:
        print(f"  vol{r['vol']} D{r['d']} 答案={r['answer']} 共识={r['consensus']} "
              f"({r['n']}/{r['total']})")


if __name__ == "__main__":
    main()
