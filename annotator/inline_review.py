"""内联标注三步审查（A 标注 → B 质疑 → C 裁定）的编排器。

对应设计见 docs/方案_内联标注三轮审查_2027-01-01.md。
三个角色都用**整卷文本**一次请求（≈70–80K token），符合 TPM 富余 / RPM 紧张的用法。

用法：
  python inline_review.py --volume 2 --tag ir1                 # 跑完整三步
  python inline_review.py --volume 2 --step a                  # 只跑 A
  python inline_review.py --volume 2 --analyse                 # 只分析已有结果
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, extract_json, parse_pipe_lines  # noqa: E402
import inline_labels as il  # noqa: E402

WORK = D / "work"

A_SYSTEM = (
    "你是小说对话标注员。你会拿到整卷小说，其中每句引语后面紧跟一个形如 "
    "<D编号|说话人> 的标记，标明这句引语的编号与当前说话人。请按指示输出。"
)
A_RULES = """
【任务】下面是整卷小说，每句「」引语后面紧跟形如 `<D123|罗伦斯>` 的标记。
D 后面是**这句引语的固定编号**，竖线后面是**当前标注的说话人**。
请逐条检查这些说话人标注，只把标错的改掉。

【重要】编号是固定的，不要重新编号、不要按顺序自己数；只改竖线后面的名字。

【判定规则】
1. 依据上下文判断是谁在说这句。——特别注意：引语紧邻的叙述里，谁说了话、谁做了动作、谁在回应谁。
2. 若这句不是任何人当场说出的台词，标注改为 `无人称引语`：
   - 纯环境声、物体声、拟声词；
   - 被当做语言材料谈论的词句（原文有「这句」「这两个字」「这个称呼」「所谓」「名为」「形容」「说法」）；
   - 单独被强调的字或词（如「加重语气说了『又』字」）；
   - 角色**明确**没有说出口的话（原文写「没有说」「还来不及说」「不确定…打不打算说」「把话吞了回去」）。
3. **反例——以下不要判无人称引语**：
   「一副『X』的表情」「仿佛在说『X』的眼神」「喊着『X』」「询问『X』」这类神态/姿态字幕、
   或当场发言，**要归给对应主体**。
   **最硬的一条**：只要原文出现了「X 说 / 道 / 问 / 回答 / 嘀咕 / 喃喃 / 心想 / 喊 / 叫」，
   就必须归给 X，**不得**判无人称引语。
4. 人物身份的揭示可能在很远的前后文，请通读全卷再决定。
5. 同一角色的称呼请全卷统一（本名优先；本名是多段式译名时取正文中出现最多的一段）。
6. 拿不准的保持原样，不要瞎改。

【输出格式】只输出你**改动过的**条目，每行一条：
D编号|新标签|不超过30字的理由
D 编号必须是原文标记里已经给出的那个编号，不要自己编。
不要输出未改动的条目，不要表头、不要解释。
"""

B_SYSTEM = "你是严格的校对员。你要从一整卷已标注的小说里挑出标注错误，只输出规定格式。"
B_RULES = """
【任务】下面是整卷小说，每句引语后面用 `<说话人>` 标了出处。
请**找出标注错误**，并给出有理有据的依据。

【重点检查】
1. 对答错位：两人快速对话时，A/B 的台词是否被调换（看紧邻的「XX 说道」「XX 回答」）。
2. 该判无人称却给了人：引号内是拟声、被谈论的词句、强调字词。
   注意：「一副『X』的表情」「仿佛在说『X』的眼神」属神态字幕，**应归给主体，不是无人称**。
3. 该给人却判了无人称：上下文有明确主体能挂住这句引语。
4. 同一场景里前后不一致：相邻几句的标注是否与原文的对话轮次矛盾。

【输出格式】每行一条举报：
D编号|你认为是的正确标签|L行号|依据（必须引用原文片段，不超过40字）
不要表头、不要解释、不要举报你没把握的。
"""

C_SYSTEM = "你是终审法官。你会看到原文、当前标注，以及一份质疑清单。你判断每条质疑是否成立。"
C_RULES = """
【任务】下面是整卷原文（含当前标注）和一份质疑清单。请逐条判断质疑是否成立。

【判断标准】
1. 只依据原文。质疑方说得很确定的，也可能错。
2. 若质疑方引用的原文片段不存在或不支持其结论，判「驳回」。
3. 若质疑指出的是"写法差异"（同一个人的不同称呼），判「驳回」，并说明。
4. 只有当你确认当前标注确实是错的，才判「成立」。

【输出格式】每行一条：
D编号|成立|新标签|不超过25字的理由
D编号|驳回|不超过25字的理由
不要表头、不要解释。
"""


def run(vol: int, text: str, model: str, system: str, rules: str, tag: str,
        max_out: int) -> str:
    payload = f"{text}\n\n{rules}"
    t0 = time.time()
    content, usage = chat(model,
                          [{"role": "system", "content": system},
                           {"role": "user", "content": payload}],
                          max_tokens=max_out, temperature=0.0, timeout=3600, tag=tag)
    print(f"  [{tag}] {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')} "
          f"completion={usage.get('completion_tokens')} finish={usage.get('_finish_reason')}",
          flush=True)
    return content


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--tag", default="ir1")
    ap.add_argument("--model-a", default="sensenova-6.9-flash")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.9-flash")
    ap.add_argument("--step", choices=["a", "b", "c", "all"], default="all")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--max-out", type=int, default=30000)
    args = ap.parse_args()

    vol = args.volume
    out_dir = WORK / "inline"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = build_records(vol)
    gold = {r["d"]: r["final"] for r in map(json.loads, (WORK / f"vol{vol}" /
            "final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def score(labels: dict[int, str]) -> tuple[int, int]:
        ok = 0
        for d, g in gold.items():
            if d in labels and (resolve_label(labels[d], reg) or labels[d]) == \
                    (resolve_label(g, reg) or g):
                ok += 1
        return ok, len(gold)

    baseline = dict(gold)
    text0 = il.render(vol, baseline)
    print(f"vol{vol}: baseline {score(baseline)[0]}/{score(baseline)[1]}")

    # --- A: 标注 ---
    if args.step in ("a", "all"):
        content = run(vol, text0, args.model_a, A_SYSTEM, A_RULES,
                      f"vol{vol}-inline-A", args.max_out)
        (out_dir / f"vol{vol}_{args.tag}_A.txt").write_text(content, encoding="utf-8")
        a_labels = dict(baseline)
        n_changed = 0
        for parts in parse_pipe_lines(content, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            try:
                d = int(parts[0][1:])
            except ValueError:
                continue
            lab = parts[1].strip()
            if d in a_labels and lab:
                a_labels[d] = lab
                n_changed += 1
        (out_dir / f"vol{vol}_{args.tag}_A.json").write_text(
            json.dumps(a_labels, ensure_ascii=False), encoding="utf-8")
        ok, n = score(a_labels)
        print(f"A（标注）改动 {n_changed} 条 → {ok}/{n} = {100*ok/n:.2f}%")
    else:
        a_labels = json.loads((out_dir / f"vol{vol}_{args.tag}_A.json").read_text(
            encoding="utf-8"))
        a_labels = {int(k): v for k, v in a_labels.items()}

    # --- B: 质疑 ---
    if args.step in ("b", "all"):
        textA = il.render(vol, a_labels)
        content = run(vol, textA, args.model_b, B_SYSTEM, B_RULES,
                      f"vol{vol}-inline-B", args.max_out)
        (out_dir / f"vol{vol}_{args.tag}_B.txt").write_text(content, encoding="utf-8")

    # --- C: 裁定 ---
    if args.step in ("c", "all"):
        btext = (out_dir / f"vol{vol}_{args.tag}_B.txt").read_text(encoding="utf-8")
        textA = il.render(vol, a_labels)
        payload = f"{textA}\n\n【质疑清单】\n{btext}\n\n{C_RULES}"
        t0 = time.time()
        content, usage = chat(args.model_c,
                              [{"role": "system", "content": C_SYSTEM},
                               {"role": "user", "content": payload}],
                              max_tokens=args.max_out, temperature=0.0,
                              timeout=3600, tag=f"vol{vol}-inline-C")
        print(f"  [C] {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')} "
              f"completion={usage.get('completion_tokens')}", flush=True)
        (out_dir / f"vol{vol}_{args.tag}_C.txt").write_text(content, encoding="utf-8")

    # --- 分析 ---
    if args.analyse or args.step == "all":
        btext = (out_dir / f"vol{vol}_{args.tag}_B.txt").read_text(encoding="utf-8")
        ctext = (out_dir / f"vol{vol}_{args.tag}_C.txt").read_text(encoding="utf-8")
        b_rows = [p for p in parse_pipe_lines(btext, min_fields=3)
                  if p[0].upper().startswith("D")]
        c_rows = [p for p in parse_pipe_lines(ctext, min_fields=2)
                  if p[0].upper().startswith("D")]
        # B 阶段举报的标签，供 C 只说"成立"而不给标签时兜底
        b_suggest = {}
        for p in b_rows:
            try:
                b_suggest[int(p[0][1:])] = p[1].strip()
            except ValueError:
                continue
        accepted = {}
        n_confirm = n_conflict = 0
        for p in c_rows:
            try:
                d = int(p[0][1:])
            except ValueError:
                continue
            verdict = p[1].strip()
            if verdict != "成立":
                continue
            label = p[2].strip() if len(p) > 2 else ""
            # 若第 3 段不像标签（太长/含标点），回退到 B 阶段的建议
            if not label or len(label) > 12:
                label = b_suggest.get(d, "")
            if not label:
                continue
            # 闸门1：C 的新标签必须与 B 的举报一致，否则视为另起炉灶
            b_lab = b_suggest.get(d, "")
            if b_lab and label != b_lab:
                n_conflict += 1
                continue
            # 闸门2：与当前标注相同 → 这是"确认无误"，不是修正，不得计入改动
            if label == a_labels.get(d, ""):
                n_confirm += 1
                continue
            accepted[d] = label
        print(f"\nB 质疑 {len(b_rows)} 条；C 裁定成立 {len(accepted)} 条"
              f"（确认无误 {n_confirm}，与B冲突 {n_conflict}）")
        final_a = dict(a_labels)
        fix = brk = 0
        for d, lab in accepted.items():
            if d not in gold:
                continue
            before = (resolve_label(final_a.get(d, ""), reg) or final_a.get(d, "")) == \
                     (resolve_label(gold[d], reg) or gold[d])
            after = (resolve_label(lab, reg) or lab) == (resolve_label(gold[d], reg) or gold[d])
            if after and not before:
                fix += 1
            if before and not after:
                brk += 1
            final_a[d] = lab
        ok_before, n = score(a_labels)
        ok_after, _ = score(final_a)
        print(f"A 后 {ok_before}/{n} = {100*ok_before/n:.2f}%")
        print(f"C 采纳 {len(accepted)} 条后 {ok_after}/{n} = {100*ok_after/n:.2f}% "
              f"(修正 +{fix} 破坏 −{brk})")


if __name__ == "__main__":
    main()
