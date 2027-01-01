"""轮次对齐器探针：验证"用区间级判断替代条目级判断"是否可行。

理论依据（sota-researcher P11 实测）
------------------------------------
错误 218 条里，59 条（41.5%）的预测值**恰好等于相邻台词的正确答案**。
主角二人组（罗伦斯↔赫萝）的互换中，**81.4%（35/43）**是这个形态。
→ 不是"认错人"，是"整段轮次错开一格"。

若这个判断成立，那么逐条独立判注定救不回它（它每一条单看都"合理"）。
唯一能修的是**区间级对齐**：先判"这一段谁在连着说"，再按区间填充条目。

本探针只回答一个问题：**模型给出的区间划分，与答案的区间划分一致吗？**
如果区间级就不准，这条路直接关闭，不必投入整卷。

用法：python annotator/probe_turn_alignment.py --vol 4 --scenes 6
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ROOT / "tools"))
from dataset import ROOT as D, read_lines, build_records  # noqa: E402
from labels import resolve_label  # noqa: E402
from novellib import llm  # noqa: E402

WORK = D / "work"
NON = "无人称引语"

RULES = """【任务】下面是小说的一小段原文，每句「」引语后面标了 `<D编号|段落序号>`。
请判断这一段的**发言区间**：谁连着说了哪几条。

【输出格式】每条区间一行，必须**从本段第一条到最后一条全部覆盖**、不重叠：
起编号|止编号|说话人
例如：D12|D15|罗伦斯

【判定规则】
1. 依据紧接着引语的叙述（谁在说、谁在回应），不要凭整体印象。
2. 同一人连着的几句台词算**一个**区间。
3. 若某条不是任何人说出口的（拟声、被谈论的词句、神态字幕、明确未说出），
   单独成一个区间，说话人写 `无人称引语`。
4. 区间必须连续：上一条的止 +1 = 下一条的起。
"""


def gold_turns(vol: int, d_start: int, d_end: int,
               gold: dict[int, str], reg: dict) -> list[tuple[int, int, str]]:
    """把答案的逐条标签压成区间。"""
    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    turns: list[tuple[int, int, str]] = []
    cur = None
    for d in range(d_start, d_end + 1):
        lab = cm(gold.get(d, ""))
        if cur and cur[2] == lab:
            cur = (cur[0], d, lab)
            turns[-1] = cur
        else:
            cur = (d, d, lab)
            turns.append(cur)
    return turns


def parse_turns(text: str) -> list[tuple[int, int, str]]:
    out = []
    for parts in llm.parse_pipe_lines(text, min_fields=3):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            a = int(parts[0][1:])
            b = int(parts[1].lstrip("D") or "0")
        except ValueError:
            continue
        out.append((a, b, parts[2].strip()))
    return out


def turn_jaccard(pred: list[tuple[int, int, str]],
                 gold: list[tuple[int, int, str]]) -> float:
    """按"切点集合"比较区间划分的相似度。

    区间划分的本质是"在哪里切"。若切点集合一致，划分就一致（标签另算）。
    """
    p_cuts = {a for a, _, _ in pred}
    g_cuts = {a for a, _, _ in gold}
    if not p_cuts and not g_cuts:
        return 1.0
    return len(p_cuts & g_cuts) / len(p_cuts | g_cuts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--tag", default="turnprobe")
    args = ap.parse_args()

    vol = args.vol
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines())}
    lines = read_lines(D / "data" / f"volume{vol}/novel.txt")
    recs = build_records(vol)
    line_of = {int(r["d"]): r["line"] for r in recs}

    rel = json.loads((WORK / f"vol{vol}" / "relations.json").read_text(encoding="utf-8"))
    scenes = rel["scenes"]

    # 取引语条数适中的场景（太少看不到轮次，太贵）
    cand = [s for s in scenes if 8 <= (s["d_end"] - s["d_start"] + 1) <= 40]
    picked = cand[: args.scenes]
    print(f"卷{vol}：从 {len(cand)} 个适中场景里取 {len(picked)} 个\n")

    jac_all, cov_all = [], []
    for sc in picked:
        ds, de = sc["d_start"], sc["d_end"]
        lo = line_of.get(ds, 1)
        hi = line_of.get(de, lo + 5)
        body = []
        for ln in range(max(1, lo - 1), min(len(lines), hi + 2) + 1):
            body.append(lines[ln - 1])
        ids = list(range(ds, de + 1))
        text = "\n".join(body)

        payload = (f"【可用称呼】\n" + "、".join(
            c["canonical"] for c in reg.get("characters", [])) +
            f"\n\n【本段引语编号】\n第 {ds} 到 {de} 条，共 {len(ids)} 条\n\n"
            f"【原文】\n{text}\n\n{RULES}")
        try:
            content, usage = llm.call(
                args.model,
                [{"role": "system", "content": "你是小说对话轮次分析员，只输出规定格式。"},
                 {"role": "user", "content": payload}],
                max_tokens=2000, temperature=0.0, timeout=600,
                tag=f"vol{vol}-{args.tag}-{ds}",
                task_key=f"turn:v{vol}:{ds}-{de}:{args.model}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {sc['scene_id']}: 失败 {type(exc).__name__}")
            continue

        pred = parse_turns(content)
        gt = gold_turns(vol, ds, de, gold, reg)

        # 覆盖检查
        covered = sum(b - a + 1 for a, b, _ in pred)
        cov = covered / len(ids) if ids else 0
        jac = turn_jaccard(pred, gt)
        jac_all.append(jac)
        cov_all.append(cov)
        print(f"  {sc['scene_id']:18s} 条数 {len(ids):3d}  "
              f"模型区间 {len(pred):2d} / 答案区间 {len(gt):2d}  "
              f"切点Jaccard {jac:.3f}  覆盖 {cov:.2f}  "
              f"prompt={usage.get('prompt_tokens')}")

    if jac_all:
        print()
        print(f"切点 Jaccard 均值 {sum(jac_all)/len(jac_all):.3f}  "
              f"最小 {min(jac_all):.3f}")
        print(f"覆盖率均值 {sum(cov_all)/len(cov_all):.2f}  最小 {min(cov_all):.2f}")
        print()
        print("判读：")
        print("  Jaccard >0.7 且覆盖 >0.95 → 区间级判断可行，值得上整卷")
        print("  Jaccard <0.5               → 区间划分本身就不准，这条关闭")


if __name__ == "__main__":
    main()
