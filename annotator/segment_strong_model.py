"""强模型分段全量标注：绕开 GLM-5.3 的 13107 输出上限。

动机
----
"换更强模型"是突破现有上限的三条路之一。模型池里有 glm-5.3 从未试过。
但 glm-5.3 的 output limit = 13107 token，整卷 1561 条全量标注必然超出（实测被截断）。

分段后每段约 390 条 → 输出约 2K token，完全在限内。
代价：损失全局视野。收益：换用未试过的强模型。

判定：分段标注的条目级准确率若 > 起点，则整卷重标是可提准路径。
      若 < 起点，说明"换个模型重标"也受限于同样的语义难点。

用法：python annotator/segment_strong_model.py --vol 4 --model glm-5.3 --seg 4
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
OUT = WORK / "inline"
NON = "无人称引语"

RULES = """【任务】下面是小说的一段原文，每句「」引语后面有 `<D编号|???>` 标记。
请为**每一条**判定说话人，把 ??? 替换成你的判断。

【判定规则】
1. 依据引语紧邻的叙述：谁说了话、谁做了动作、谁在回应谁。
2. 若这句不是任何人当场说出的台词（纯环境声/物体声/拟声词、被当作语言材料谈论的词句、
   单独被强调的字词、角色明确没说出的话），标 `无人称引语`。
3. 反例——以下**不要**判无人称：「一副『X』的表情」「仿佛在说『X』的眼神」「喊着『X』」
   这类神态/姿态字幕或当场发言，要归给对应主体。
   **最硬的一条**：只要原文出现「X 说/道/问/回答/嘀咕/喃喃/心想/喊/叫」，就必须归给 X。
4. 说话人从下面的角色表里选；角色表里没有的用正文里出现过的稳定泛称。

【输出格式】每条一行，必须覆盖全部条目：
D编号|说话人
不要表头、不要解释。
"""


def build_segments(vol: int, seg: int) -> list[tuple[int, int]]:
    """按场景聚合成分段，避免在对话中间切断。返回 [(d_start, d_end)]。"""
    rel = json.loads((WORK / f"vol{vol}" / "relations.json").read_text(encoding="utf-8"))
    scenes = rel["scenes"]
    total = scenes[-1]["d_end"] - scenes[0]["d_start"] + 1
    target = total / seg
    out: list[tuple[int, int]] = []
    cur_start = scenes[0]["d_start"]
    cur_end = cur_start
    for sc in scenes:
        cur_end = sc["d_end"]
        if (cur_end - cur_start + 1) >= target and len(out) < seg - 1:
            out.append((cur_start, cur_end))
            cur_start = cur_end + 1
    if cur_start <= scenes[-1]["d_end"]:
        out.append((cur_start, scenes[-1]["d_end"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--model", default="glm-5.3")
    ap.add_argument("--seg", type=int, default=4)
    ap.add_argument("--tag", default="segstrong")
    args = ap.parse_args()

    vol = args.vol
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines())}
    lines = read_lines(D / "data" / f"volume{vol}/novel.txt")
    recs = build_records(vol)
    line_of = {int(r["d"]): r["line"] for r in recs}
    quote_of = {int(r["d"]): (r.get("quote") or "") for r in recs}
    names = [c["canonical"] for c in reg.get("characters", [])]
    n = len(gold)

    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    start = {}
    for line in (ANN / "results" / f"baseline_vol{vol}_final" /
                 "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass

    def sc(lab: dict[int, str]) -> int:
        return sum(1 for d, g in gold.items()
                   if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

    segs = build_segments(vol, args.seg)
    print(f"卷{vol}：{n} 条，起点 {100*sc(start)/n:.2f}%，分 {len(segs)} 段")
    for s, e in segs:
        print(f"  段 D{s}-D{e}（{e-s+1} 条）")

    labels: dict[int, str] = {}
    total_pt = total_ct = 0
    for i, (ds, de) in enumerate(segs, 1):
        lo = line_of.get(ds, 1)
        hi = line_of.get(de, lo + 5)
        body = lines[max(0, lo - 1): min(len(lines), hi + 1)]
        marked = []
        for ln in range(max(1, lo - 1), min(len(lines), hi + 1) + 1):
            marked.append(lines[ln - 1])
        # 把本段引语渲染成内联 ??? 便于模型定位
        texts = []
        ids_by_line: dict[int, list[int]] = {}
        for d in range(ds, de + 1):
            ln = line_of.get(d)
            if ln:
                ids_by_line.setdefault(ln, []).append(d)
        import re as _re
        QRE = _re.compile(r"「([^」]{0,400})」")
        for ln in range(max(1, lo - 1), min(len(lines), hi + 1) + 1):
            raw = lines[ln - 1]
            ids = ids_by_line.get(ln, [])
            if ids:
                it = iter(ids)

                def repl(m, it=it):
                    d = next(it, None)
                    return m.group(0) if d is None else f"{m.group(0)}<D{d}|???>"
                raw = QRE.sub(repl, raw)
            texts.append(raw)
        payload = (f"【角色表】\n" + "、".join(names) + "\n\n"
                   f"【本段原文】（D{i} 段，{ds} 到 {de}）\n" + "\n".join(texts)
                   + f"\n\n{RULES}")
        try:
            content, usage = llm.call(
                args.model,
                [{"role": "system", "content": "你是小说对话标注员，按给定格式输出。"},
                 {"role": "user", "content": payload}],
                max_tokens=13000, temperature=0.0, timeout=1800,
                tag=f"vol{vol}-{args.tag}-{i}",
                task_key=f"segstrong:v{vol}:{ds}-{de}:{args.model}",
                self_check=llm.check_not_empty())
        except Exception as exc:  # noqa: BLE001
            print(f"  段{i}: 失败 {type(exc).__name__}: {str(exc)[:100]}")
            continue
        total_pt += int(usage.get("prompt_tokens") or 0)
        total_ct += int(usage.get("completion_tokens") or 0)
        got = 0
        for parts in llm.parse_pipe_lines(content, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            try:
                d = int(parts[0][1:])
            except ValueError:
                continue
            if ds <= d <= de:
                labels[d] = parts[1].strip()
                got += 1
        print(f"  段{i}: 取回 {got}/{de-ds+1}  "
              f"prompt={usage.get('prompt_tokens')} "
              f"comp={usage.get('completion_tokens')} "
              f"finish={usage.get('_finish_reason')}")

    cov = len(labels)
    ok = sc(labels)
    print()
    print(f"覆盖 {cov}/{n} = {100*cov/n:.1f}%   总 token: prompt {total_pt} / comp {total_ct}")
    print(f"分段标注 {ok}/{n} = {100*ok/n:.2f}%   "
          f"（起点 {100*sc(start)/n:.2f}%，6.9-flash 纯A 93.27%）")
    if cov < n * 0.9:
        print("⚠ 覆盖率不足 90%，分数不可直接比较")
    (OUT / f"vol{vol}_{args.tag}.json").write_text(
        json.dumps({str(k): v for k, v in labels.items()}, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
