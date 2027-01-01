"""模型池探针：确认 glm-5.3 / kimi-k3 / agnes 这些未用过的模型是否可用、能力如何。

背景：项目一直只用 deepseek-flash / 6.9-flash / 6.8-flash-lite。
opencode.jsonc 里还有 glm-5.3、kimi-k3（sensenova-pool）和 agnes-3.1-flash 等。
换更强模型是突破现有上限的三条路之一，从未试过。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "tools"))
from novellib import llm  # noqa: E402

PROBE = [
    "sensenova-6.9-flash",
    "sensenova-6.8-flash-lite",
    "deepseek-flash",
    "glm-5.3",
    "kimi-k3",
]

TASK = """判断下面这句引语的说话人是谁。只能从选项中选一个，直接输出选项，不要解释。
选项：罗伦斯 / 赫萝 / 无人称引语

原文：
赫萝把苹果递过来，笑着说：「吃吧，旅行商人。」
罗伦斯接过，苦笑着回答：「谢谢你啊。」

问：「吃吧，旅行商人。」这句是谁说的？"""


def main() -> None:
    print(f"{'模型':28s} {'结果':16s} {'prompt':>8s} {'comp':>6s} {'秒':>6s}")
    for m in PROBE:
        t0 = time.time()
        try:
            content, usage = llm.call(
                m, [{"role": "user", "content": TASK}],
                max_tokens=64, temperature=0.0, timeout=120,
                tag=f"probe-{m}", task_key=f"probe-v1-{m}", use_cache=True)
            ans = content.strip().splitlines()[0][:14] if content.strip() else "<空>"
            dt = round(time.time() - t0, 1)
            print(f"{m:28s} {ans:16s} {usage.get('prompt_tokens'):>8} "
                  f"{usage.get('completion_tokens'):>6} {dt:>6}")
        except Exception as exc:  # noqa: BLE001
            print(f"{m:28s} 失败：{type(exc).__name__}: {str(exc)[:60]}")


if __name__ == "__main__":
    main()
