"""多轮扰动：用多个不同的 A（换模型/换温度/换提示词）制造多批"变化"，
让 B 逐批反弹，取并集。

理论依据（docs/发现_B阶段是反弹器_2027-01-01.md）：
  B 对"一直没变的标注"零敏感，但对"刚被改过的标注"74% 能抓出错误。
  所以静默错误（起点就有的）必须被"搅动"一次才可能被发现。
  单轮 A 只能搅动一部分；多轮 A 用不同扰动源，覆盖更多错误。

每轮流程：
  起点标注  --A_i-->  新标注  --B-->  质疑清单  --C-->  裁定  --> 采纳后的一版
把所有轮次的"采纳"合并，按多数票决定最终标签。

用法：
  python inline_perturb.py --vols 4 --rounds 4
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_review as irv  # noqa: E402

WORK = D / "work"

# 四个扰动源：不同模型 × 不同侧重
PERTURBERS = [
    ("sensenova-6.9-flash", 0.0, "标准"),
    ("deepseek-flash", 0.3, "标准"),
    ("sensenova-6.8-flash-lite", 0.0, "标准"),
    ("sensenova-6.9-flash", 0.6, "标准"),
]


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_bc(b_raw: str, c_raw: str, start: dict[int, str] | None = None) -> dict[int, str]:
    start = start or {}
    b_sug = {}
    for parts in parse_pipe_lines(b_raw, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            b_sug[int(parts[0][1:])] = parts[1].strip()
        except ValueError:
            continue
    accepted = {}
    for parts in parse_pipe_lines(c_raw, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        if parts[1].strip() != "成立":
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        lab = parts[2].strip() if len(parts) > 2 else ""
        if not lab or len(lab) > 12:
            lab = b_sug.get(d, "")
        # 与当前标注相同 = 确认无误，不是修正（历史虚采纳 bug，见 docs/撤回_ABC_98.5_结论_2027-01-01.md）
        if lab and b_sug.get(d, lab) == lab and lab != start.get(d, ""):
            accepted[d] = lab
    return accepted


def parse_a(a_raw: str) -> dict[int, str]:
    out = {}
    for parts in parse_pipe_lines(a_raw, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            out[int(parts[0][1:])] = parts[1].strip()
        except ValueError:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", nargs="+", type=int, default=[4])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--start-tag", default="final")
    ap.add_argument("--model-b", default="deepseek-flash")
    ap.add_argument("--model-c", default="sensenova-6.9-flash")
    args = ap.parse_args()

    out = WORK / "inline"
    for vol in args.vols:
        gold = {r["d"]: r["final"] for r in load_jsonl(
            WORK / f"vol{vol}/final_decisions.jsonl")}
        reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))

        def canon(x):
            return resolve_label(x, reg) or x

        def score(labels):
            return sum(1 for d, g in gold.items()
                       if d in labels and canon(labels[d]) == canon(g))

        # 起点：方案7 预测
        start = {}
        for line in (ANN / "results" / f"baseline_vol{vol}_{args.start_tag}" /
                     "raw_output.txt").read_text(encoding="utf-8").splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                try:
                    start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
                except ValueError:
                    pass
        n = len(gold)
        print(f"\n=== vol{vol} 起点 {score(start)}/{n} = {100*score(start)/n:.2f}% ===",
              flush=True)

        votes: dict[int, list[str]] = {}
        for k in range(min(args.rounds, len(PERTURBERS))):
            model_a, temp, note = PERTURBERS[k]
            tag = f"pert{k}"
            text = il.render(vol, start)
            t0 = time.time()
            a_raw, usage = chat(model_a,
                                [{"role": "system", "content": irv.A_SYSTEM},
                                 {"role": "user", "content": f"{text}\n\n{irv.A_RULES}"}],
                                max_tokens=30000, temperature=temp, timeout=3600,
                                tag=f"vol{vol}-{tag}-A")
            a_labels = dict(start)
            a_labels.update(parse_a(a_raw))
            a_changed = sum(1 for d in a_labels if canon(a_labels[d]) != canon(start.get(d, "")))
            (out / f"vol{vol}_{tag}_A.json").write_text(
                json.dumps({str(k2): v for k2, v in a_labels.items()}, ensure_ascii=False),
                encoding="utf-8")

            textA = il.render(vol, a_labels)
            b_raw = irv.run(vol, textA, args.model_b, irv.B_SYSTEM, irv.B_RULES,
                            f"vol{vol}-{tag}-B", 30000)
            c_raw, _ = chat(args.model_c,
                            [{"role": "system", "content": irv.C_SYSTEM},
                             {"role": "user", "content":
                              f"{textA}\n\n【质疑清单】\n{b_raw}\n\n{irv.C_RULES}"}],
                            max_tokens=30000, temperature=0.0, timeout=3600,
                            tag=f"vol{vol}-{tag}-C")
            accepted = parse_bc(b_raw, c_raw, a_labels)
            (out / f"vol{vol}_{tag}_B.txt").write_text(b_raw, encoding="utf-8")
            (out / f"vol{vol}_{tag}_C.txt").write_text(c_raw, encoding="utf-8")
            print(f"  轮{k} [{model_a} T={temp}] A改{a_changed} B/C采纳{len(accepted)} "
                  f"({round(time.time()-t0,0)}s)", flush=True)
            for d, lab in accepted.items():
                votes.setdefault(d, []).append(lab)

        final = dict(start)
        adopted = {}
        for d, labs in votes.items():
            cnt = Counter(labs)
            top, freq = cnt.most_common(1)[0]
            if freq >= 2:            # 至少两轮一致
                final[d] = top
                adopted[d] = top
        ok = score(final)
        print(f"  → 合并采纳 {len(adopted)} 条：{ok}/{n} = {100*ok/n:.2f}%", flush=True)
        (out / f"vol{vol}_perturb.json").write_text(
            json.dumps({str(k2): v for k2, v in final.items()}, ensure_ascii=False),
            encoding="utf-8")


if __name__ == "__main__":
    main()
