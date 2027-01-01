"""验证「网关账号池轮换导致 temperature=0 仍不确定」这个假设。

背景：一环实测「同 prompt、同参数，跨批次差 30%（211 vs 268）」，
而同批次内部很稳（Jaccard 0.84–0.88）。
网关是 28 账号池（sens_client.py 头注释 "rotates accounts"），
若不同账号落到不同后端，同一 prompt 的结果会系统性偏移。

做法：同一 prompt 连续调用 N 次（无缓存），记录
  1. 结果是否一致（Jaccard）
  2. 响应头里的后端标识（_backend）
  3. completion_tokens 的波动
若 2 在变而 1 也在变 → 账号轮换是主因；若 2 不变而 1 变 → 是模型自身不确定。
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from novellib import llm  # noqa: E402

# 一个有确定答案但需要推理的题目，便于观察偏移
TASK = """逐条判断下面 10 句引语各是谁说的，只能从 [罗伦斯, 赫萝, 无人称引语] 里选。
每行输出 `编号|说话人`，不要解释，必须输出 10 行。

1.「这袋麦子成色不错。」
2.罗伦斯点头：「确实。」
3.赫萝笑了：「你倒是识货。」
4.「那就成交吧。」
5.「所谓『行规』，就是这么回事。」
6.罗伦斯皱眉：「你又要多要价。」
7.「哼。」
8.赫萝甩了甩尾巴：「随你怎么想。」
9.「成交。」
10.「罗伦斯叹了口气。」
"""


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--model", default="sensenova-6.9-flash")
    ap.add_argument("--max-out", type=int, default=200)
    args = ap.parse_args()

    runs = []
    print(f"同一 prompt 连跑 {args.n} 次，模型 {args.model}\n")
    print(f"{'#':>2s} {'行数':>4s} {'comp':>5s} {'秒':>5s}  {'后端标识':40s} 结果摘要")
    for i in range(args.n):
        t0 = time.time()
        try:
            content, usage = llm.call(
                args.model, [{"role": "user", "content": TASK}],
                max_tokens=args.max_out, temperature=0.0, timeout=180,
                tag=f"stab{i}", use_cache=False)
        except Exception as exc:  # noqa: BLE001
            print(f"{i:>2d}  失败：{type(exc).__name__}: {str(exc)[:60]}")
            continue
        rows = llm.parse_pipe_lines(content, min_fields=2)
        run = {r[0]: r[1] for r in rows}
        bd = usage.get("_backend") or {}
        bstr = " ".join(f"{k}={v}" for k, v in bd.items())[:40] or "（无头信息）"
        print(f"{i:>2d} {len(rows):>4d} {usage.get('completion_tokens'):>5} "
              f"{round(time.time()-t0,1):>5}  {bstr:40s} "
              f"{';'.join(list(run.values())[:5])[:40]}")
        runs.append((run, bd, usage.get("completion_tokens")))

    if len(runs) < 2:
        print("\n有效次数不足，无法比对")
        return

    print()
    print("=== 两两 Jaccard（按编号-标签对比较）===")
    sets = [{f"{k}|{v}" for k, v in r[0].items()} for r in runs]
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            vals.append(jaccard(sets[i], sets[j]))
    print(f"  均值 {sum(vals)/len(vals):.4f}  最小 {min(vals):.4f}  最大 {max(vals):.4f}")

    print()
    print("=== 后端标识是否变化 ===")
    uniq = {str(r[1]) for r in runs}
    print(f"  不同后端标识 {len(uniq)} 种")
    for u in uniq:
        print(f"    {u[:100]}")

    print()
    print("=== completion_tokens 波动 ===")
    cts = [r[2] for r in runs if r[2]]
    if cts:
        print(f"  min {min(cts)} / max {max(cts)} / 极差 {max(cts)-min(cts)}")

    print()
    print("判读：")
    print("  后端标识变 + Jaccard < 1  → 账号轮换是主因（可用固定后端或多数表决解决）")
    print("  后端标识不变 + Jaccard < 1 → 模型自身不确定（需多数表决，无法归因）")


if __name__ == "__main__":
    main()
