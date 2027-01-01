"""内联方案的变体批量实验（真正跑模型，不是复算）。

变体：
  skip_a   跳过 A，直接在答案 v2 上跑 B+C
  bc3      B+C 跑三次，每条的"成立"取 ≥2 票（更保守）
  mix      B 用 deepseek-flash、C 用 sensenova-6.9-flash（换家族）

用法：python inline_experiment.py --variant skip_a --vols 4 5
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
from sens_client import chat, parse_pipe_lines  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_review as irv  # noqa: E402

WORK = D / "work"


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_b(text: str) -> dict[int, str]:
    out = {}
    for parts in parse_pipe_lines(text, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            out[int(parts[0][1:])] = parts[1].strip()
        except ValueError:
            continue
    return out


def parse_c(text: str) -> dict[int, str]:
    out = {}
    for parts in parse_pipe_lines(text, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        if parts[1].strip() != "成立":
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        lab = parts[2].strip() if len(parts) > 2 else ""
        out[d] = lab
    return out


def run_bc(vol: int, start: dict[int, str], model_b: str, model_c: str,
           tag: str) -> tuple[dict[int, str], int, int]:
    """B 质疑 → C 裁定。返回 (真正被改动的标签, B 举报数, C 成立数)。

    采纳闸门（三条全满足才算改动）：
      1. C 判「成立」；
      2. C 给的标签与**当前标注不同**——相同意味着"确认原标注无误"，不是修正；
      3. C 的标签与 B 的举报一致——否则视为另起炉灶。
    历史 bug：曾只判断标签非空，导致"成立 + 原标签"被记为一次修正（虚采纳），
    详见 docs/撤回_ABC_98.5_结论_2027-01-01.md。
    """
    text = il.render(vol, start)
    b_raw = irv.run(vol, text, model_b, irv.B_SYSTEM, irv.B_RULES,
                    f"vol{vol}-{tag}-B", 30000)
    (WORK / "inline" / f"vol{vol}_{tag}_B.txt").write_text(b_raw, encoding="utf-8")
    b_sug = parse_b(b_raw)
    payload = f"{text}\n\n【质疑清单】\n{b_raw}\n\n{irv.C_RULES}"
    t0 = time.time()
    c_raw, usage = chat(model_c,
                        [{"role": "system", "content": irv.C_SYSTEM},
                         {"role": "user", "content": payload}],
                        max_tokens=30000, temperature=0.0, timeout=3600,
                        tag=f"vol{vol}-{tag}-C")
    print(f"    C {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')}", flush=True)
    (WORK / "inline" / f"vol{vol}_{tag}_C.txt").write_text(c_raw, encoding="utf-8")
    c_ok = parse_c(c_raw)
    accepted = {}
    n_confirm = n_conflict = 0
    for d, lab in c_ok.items():
        if not lab or len(lab) > 12:
            lab = b_sug.get(d, "")
        if not lab:
            continue
        if b_sug.get(d, lab) != lab:      # 闸门 3
            n_conflict += 1
            continue
        if start.get(d, "") == lab:        # 闸门 2：相同即确认，不算改动
            n_confirm += 1
            continue
        accepted[d] = lab
    print(f"    C 成立 {len(c_ok)}：确认无误 {n_confirm}，与B冲突 {n_conflict}，"
          f"真采纳 {len(accepted)}", flush=True)
    return accepted, len(b_sug), len(c_ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["skip_a", "bc3", "mix"])
    ap.add_argument("--vols", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--max-out", type=int, default=30000)
    args = ap.parse_args()

    out = WORK / "inline"
    total_ok = total_n = 0
    for vol in args.vols:
        gold = {r["d"]: r["final"] for r in load_jsonl(
            WORK / f"vol{vol}/final_decisions.jsonl")}
        reg = json.loads((WORK / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
        n = len(gold)

        def score(labels):
            return sum(1 for d, g in gold.items()
                       if d in labels and (resolve_label(labels[d], reg) or labels[d])
                       == (resolve_label(g, reg) or g))

        base = dict(gold)
        print(f"\n=== vol{vol} {args.variant} | baseline {score(base)}/{n} ===", flush=True)

        if args.variant == "skip_a":
            acc, nb, nc = run_bc(vol, base, "deepseek-flash", "sensenova-6.9-flash",
                                 f"{args.variant}")
            final = dict(base); final.update(acc)
        elif args.variant == "bc3":
            votes: dict[int, list[str]] = {}
            for k in range(3):
                acc, nb, nc = run_bc(vol, base, "deepseek-flash", "sensenova-6.9-flash",
                                     f"{args.variant}{k}")
                for d, lab in acc.items():
                    votes.setdefault(d, []).append(lab)
            final = dict(base)
            for d, labs in votes.items():
                if len(labs) >= 2:
                    final[d] = max(set(labs), key=labs.count)
            acc = {d: final[d] for d in votes if len(votes[d]) >= 2}
        else:  # mix
            acc, nb, nc = run_bc(vol, base, "sensenova-6.9-flash", "deepseek-flash",
                                 f"{args.variant}")
            final = dict(base); final.update(acc)

        ok = score(final)
        total_ok += ok
        total_n += n
        print(f"  → 采纳 {len(acc)} 条，{ok}/{n} = {100*ok/n:.2f}%", flush=True)
        (out / f"vol{vol}_{args.variant}.json").write_text(
            json.dumps({str(k): v for k, v in final.items()}, ensure_ascii=False),
            encoding="utf-8")
    print(f"\n{'='*50}\n{args.variant} 合计 {total_ok}/{total_n} = "
          f"{100*total_ok/max(total_n,1):.2f}%")


if __name__ == "__main__":
    main()
