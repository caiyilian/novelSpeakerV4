"""评测 CLI 的口径自测：证明三口径在构造用例上会分开。

这是评测器的"评测器"，防止口径回归。任何改动 eval_cli 前先跑这个。
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ANN.parent / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ANN.parent))

from annotator.eval_cli import score  # noqa: E402

# 构造一个小 registry：罗伦斯有别名「克拉福•罗伦斯」，赫萝有敬称场景
REG = {
    "characters": [
        {"canonical": "罗伦斯", "unique_aliases": ["克拉福•罗伦斯"],
         "labels": ["罗伦斯", "克拉福•罗伦斯"], "kind": "person", "generic": False},
        {"canonical": "赫萝", "unique_aliases": ["贤狼赫萝"],
         "labels": ["赫萝", "贤狼赫萝"], "kind": "person", "generic": False},
        {"canonical": "商人", "unique_aliases": [],
         "labels": ["商人"], "kind": "person", "generic": True},
    ],
    "special_labels": ["无人称引语"],
    "label_map": {"克拉福•罗伦斯": "罗伦斯", "贤狼赫萝": "赫萝"},
    "version": 1,
    "volume": 1,
}


def case(name: str, pred: dict, gold: dict, expect: tuple[int, int, int]) -> bool:
    r = score(pred, gold, REG)
    got = (r["strict"], r["attribution"], r["normalized"])
    ok = got == expect
    flag = "✅" if ok else "❌"
    print(f"{flag} {name}")
    print(f"     严格={got[0]} 归属={got[1]} 归一后={got[2]}  期望={expect}")
    if not ok:
        for d, g, p in r["wrong"][:3]:
            print(f"     D{d}: 答案={g} 预测={p}")
    return ok


def main() -> None:
    all_ok = True

    # 1. 完全相同：三口径一致
    all_ok &= case("完全正确 → 三口径全对",
                   {1: "罗伦斯", 2: "赫萝"},
                   {1: "罗伦斯", 2: "赫萝"}, (2, 2, 2))

    # 2. 用了别名：严格错，归属对
    all_ok &= case("预测用别名 → 严格错、归属对",
                   {1: "克拉福•罗伦斯", 2: "赫萝"},
                   {1: "罗伦斯", 2: "赫萝"}, (1, 2, 2))

    # 3. 泛称 vs 具体：归属不应合并
    all_ok &= case("预测泛称「商人」vs 答案「罗伦斯」→ 应全错",
                   {1: "商人"},
                   {1: "罗伦斯"}, (0, 0, 0))

    # 4. 缺失条目
    all_ok &= case("缺失条目 → 不计入任何口径",
                   {1: "罗伦斯"},
                   {1: "罗伦斯", 2: "赫萝"}, (1, 1, 1))

    # 5. 无人称 vs 人物
    all_ok &= case("预测无人称 vs 答案人物 → 全错",
                   {1: "无人称引语"},
                   {1: "罗伦斯"}, (0, 0, 0))

    # 6. 空字符串预测视为缺失
    all_ok &= case("空预测 → 视为缺失",
                   {1: ""},
                   {1: "罗伦斯"}, (0, 0, 0))

    print()
    print("全部通过" if all_ok else "存在口径回归，请检查 eval_cli")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
