"""锚定 + 交替填充：纯规则修复"交替错位"，零模型调用。

问题
----
sota 实测：主角二人组（罗伦斯↔赫萝）的 43 条错误里，**81.4%（35/43）的预测值
恰好等于相邻台词的正确答案** —— 整体错开一格，不是认错人。

为什么"区间对齐"救不了：答案 30 条压成 27 个区间（只有 3 处同人连说），
模型也是每条一切。**切点完全一致，区间对齐无事可做。**

为什么"强制 ABAB"也不work：仓库实测交替填充精度 51.0%，等于抛硬币 ——
因为它按位置硬交替，没有锚点。

本方案的关键区别：**先用"有明确说话证据"的条目做锚点，再在锚点之间交替填充。**
锚点来自原文正则（`X 说/道/回答/嘀咕`），是可验证的，不是模型判断。

用法：python annotator/anchor_alternation.py --vols 3 4 5
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, read_lines, build_records  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"
NON = "无人称引语"

# 紧跟引语之后的显式说话人（后置式）
POST_RE = re.compile(
    r"」[^「]{0,12}?(?P<name>[^\s，。、「」]{2,8})(?:先生|小姐|大人)?"
    r"(?:说道|说道|说|道|问道|回答|答道|嘀咕|喃喃|喊道|叫道|低声说|接着说)")
# 引语之前的显式说话人（前置式）：X 说：「
PRE_RE = re.compile(
    r"(?P<name>[^\s，。、「」]{2,8})(?:说道|问道|回答|答道|嘀咕|喃喃|喊道|低声说|笑着说)"
    r"[^「]{0,8}「")
# 否定/未完成，这些不算"说出"
NEG_RE = re.compile(r"(没有说|没说|还来不及|来不及|不敢|没敢|吞了回去|险些|忍住了)")


def load_start(vol: int) -> dict[int, str]:
    out: dict[int, str] = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


def build_anchors(vol: int, names: list[str]) -> dict[int, str]:
    """从原文抽取"显式证据"锚点。返回 {d: 人名}。

    只取强证据：名字紧跟说话动词，且同一句里没有否定词。
    """
    lines = read_lines(D / "data" / f"volume{vol}/novel.txt")
    recs = build_records(vol)
    name_re = re.compile("|".join(re.escape(n) for n in
                                  sorted(names, key=len, reverse=True))) if names else None
    anchors: dict[int, str] = {}
    for r in recs:
        d = int(r["d"])
        ln = r["line"]
        if ln < 1 or ln > len(lines):
            continue
        text = lines[ln - 1]
        if NEG_RE.search(text):
            continue
        for rx in (POST_RE, PRE_RE):
            for m in rx.finditer(text):
                cand = m.group("name")
                if not name_re:
                    continue
                hit = name_re.findall(cand)
                if hit:
                    anchors[d] = hit[0]
                    break
            if d in anchors:
                break
    return anchors


def fill_alternation(start: dict[int, str], scenes: list[dict],
                     anchors: dict[int, str], names: list[str]) -> dict[int, str]:
    """在锚点之间按交替填充。

    规则：一个场景内，若锚点把区间切成若干段，每段两端若锚定了不同的人，
    则段内按交替填充；若两端同一人或只有一端锚定，保留原标注。
    """
    out = dict(start)
    for sc in scenes:
        ds, de = sc["d_start"], sc["d_end"]
        seg = [d for d in range(ds, de + 1) if d in start]
        if len(seg) < 3:
            continue
        anchors_in = [(d, anchors[d]) for d in seg if d in anchors]
        if len(anchors_in) < 2:
            continue
        for i in range(len(anchors_in) - 1):
            (d1, p1), (d2, p2) = anchors_in[i], anchors_in[i + 1]
            if p1 == p2 or d2 - d1 < 2:
                continue
            # 只在 2 人场景里交替（多人交替无意义）
            others = {a for _, a in anchors_in} - {p1, p2}
            if others:
                continue
            for off, d in enumerate(range(d1 + 1, d2)):
                if d in anchors or d not in start:
                    continue
                # 只改"人→人"，不碰无人称（那是另一个问题）
                if start[d] == NON:
                    continue
                out[d] = p2 if off % 2 == 0 else p1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--dry", action="store_true", help="只统计锚点，不写产物")
    args = ap.parse_args()

    total_ok = total_n = 0
    for vol in args.vols:
        reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            WORK / f"vol{vol}/final_decisions.jsonl").read_text(
                encoding="utf-8").splitlines())}
        names = [c["canonical"] for c in reg.get("characters", [])]

        def cm(x: str) -> str:
            return resolve_label(x, reg) or x

        start = load_start(vol)
        anchors = build_anchors(vol, names)
        rel = json.loads((WORK / f"vol{vol}" / "relations.json").read_text(encoding="utf-8"))
        filled = fill_alternation(start, rel["scenes"], anchors, names)

        n = len(gold)

        def sc(lab: dict[int, str]) -> int:
            return sum(1 for d, g in gold.items()
                       if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

        s0, s1 = sc(start), sc(filled)
        chg = [d for d in filled if start.get(d) != filled.get(d)]
        fix = sum(1 for d in chg if cm(filled[d]) == cm(gold.get(d, "@@")))
        brk = sum(1 for d in chg if cm(start.get(d, "")) == cm(gold.get(d, "@@")))

        print(f"卷{vol}: 锚点 {len(anchors)} 条  "
              f"起点 {100*s0/n:.2f}% → 填充后 {100*s1/n:.2f}%  "
              f"(净 {s1-s0:+d})")
        print(f"        改动 {len(chg)} 条：修正 {fix} / 破坏 {brk}")
        total_ok += s1
        total_n += n

    print(f"\n合并：{100*total_ok/total_n:.2f}%")


if __name__ == "__main__":
    main()
