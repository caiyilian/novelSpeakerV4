"""验证规则修复效果：卷4 上用修复后的 A_RULES 跑一次纯 A，看"人→无人称"改动是否减少。

对比基准（修复前，来自 abc-auditor 的 E1/E2 实测）：
  卷4 A 的「人名→无人称」破坏 55 条（100% 集中在此卷）
  五卷合计 350 坏 / 45 对

判定标准：
  1. 「人名→无人称」改动的精确率应从 ~11% 提升到 >50%
  2. 净收益（改对 - 改坏）应 > 0
  3. 总改动量应下降（说明 A 不再被规则冲突激发）

用法：python annotator/verify_rule_fix.py --vol 4
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ANN))
sys.path.insert(0, str(ROOT))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import parse_pipe_lines  # noqa: E402
from tools.llm_layer import call, check_line_count  # noqa: E402
import inline_labels as il  # noqa: E402
import inline_review as irv  # noqa: E402

WORK = D / "work"
OUT = WORK / "inline"
NON = "无人称引语"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", type=int, default=4)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--tag", default="rulfix")
    args = ap.parse_args()

    vol = args.vol
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines())}
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))

    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    start = load_start(vol)
    n = len(gold)

    def score(lab: dict[int, str]) -> int:
        return sum(1 for d, g in gold.items()
                   if d in lab and lab.get(d) and cm(lab[d]) == cm(g))

    text = il.render(vol, start)
    payload = f"{text}\n\n{irv.A_RULES}"
    # 自检：A 只输出改动条目，无法预估精确行数；只卡"非空"
    content, usage = call(args.model,
                          [{"role": "system", "content": irv.A_SYSTEM},
                           {"role": "user", "content": payload}],
                          max_tokens=30000, temperature=0.0, timeout=3600,
                          tag=f"vol{vol}-{args.tag}-A", task_key=f"rulfix:a:vol{vol}")
    (OUT / f"vol{vol}_{args.tag}_A.txt").write_text(content, encoding="utf-8")

    after = dict(start)
    n_chg = 0
    for parts in parse_pipe_lines(content, min_fields=2):
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        if d in after and parts[1].strip():
            after[d] = parts[1].strip()
            n_chg += 1

    # 改动方向统计
    dirs: dict[str, list[int]] = {}
    for d in after:
        if d not in start or after[d] == start[d]:
            continue
        a_non = cm(after[d]) == NON
        b_non = cm(start[d]) == NON
        if a_non and not b_non:
            k = "人名→无人称"
        elif b_non and not a_non:
            k = "无人称→人名"
        else:
            k = "人名→人名"
        hit = cm(after[d]) == cm(gold.get(d, "@@"))
        slot = dirs.setdefault(k, [0, 0, 0])   # [改动数, 改对, 改坏]
        slot[0] += 1
        slot[1 if hit else 2] += 1

    s0, s1 = score(start), score(after)
    print(f"\n卷{vol} 规则修复后单跑 A：")
    print(f"  起点 {100*s0/n:.2f}%  A后 {100*s1/n:.2f}%  净 {s1-s0:+d} 条")
    print(f"  改动 {n_chg} 条（修复前卷4 实测 105–231 条）")
    print(f"  prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')}")
    print()
    print(f"  {'方向':<14s}{'改动':>6s}{'改对':>6s}{'改坏':>6s}{'精确率':>8s}")
    for k, (c, ok, bad) in sorted(dirs.items(), key=lambda kv: -kv[1][0]):
        prec = 100 * ok / max(c, 1)
        print(f"  {k:<14s}{c:>6d}{ok:>6d}{bad:>6d}{prec:>7.1f}%")
    print()
    tot_ok = sum(v[1] for v in dirs.values())
    tot_bad = sum(v[2] for v in dirs.values())
    print(f"  合计 改对 {tot_ok} / 改坏 {tot_bad} = 净 {tot_ok-tot_bad:+d}")
    print()
    print("判定：")
    print(f"  1. 人名→无人称 精确率 >50%？ "
          f"{'✅' if dirs.get('人名→无人称', [0,0,1])[1] / max(dirs.get('人名→无人称',[1,0,0])[0],1) > 0.5 else '❌'}")
    print(f"  2. 净收益 > 0？ {'✅' if s1 > s0 else '❌'}")


if __name__ == "__main__":
    main()
