"""prompt 泄漏检查：拦「把被审方的答案/推理喂回 prompt」这一类错误。

为什么需要它
------------
二环 ABC 的四轮实验里，我（abc-auditor）连续三次犯同一个错，
每次都是把**被审方的信息**泄漏进 prompt，导致被测方直接抄答案：

  1. E2：把 A 的改动理由一起给 B
     → B 的理由与 A **逐字相同**（vol4 run3 = 61/70、vol5 run1 = 27/86），召回 0.3%
  2. E1：未校验 D 类映射（"叙述字幕"被当成无人称）
     → 但这轮更隐蔽的问题是分类提示词本身在暗示答案
  3. E3：上下文内联了**起点标签**，等于告诉仲裁"周围全是甲的答案"
     → 仲裁 19/20 全选「甲」，起点对档虚高到 100%

第 3 次是**靠"准确率与净收益自相矛盾"才抓出来的**（报告"40% 准确率 + 净 +5"）。
靠数字矛盾抓 bug 太晚了 —— 应该在构造完 prompt 时就机检。

用法
----
    from novellib import prompts
    leaks = prompts.prompt_leak_check(prompt, forbidden=["罗伦斯", "赫萝"],
                                      min_len=4)
    if leaks:
        raise ValueError(f"prompt 泄漏：{leaks}")

    # 需要允许某些区域（比如原文本身就含这些词）
    leaks = prompts.prompt_leak_check(
        prompt, forbidden=["赫萝"],
        allowed_context=["L1016: 赫萝继续说"])

设计要点
--------
- **min_len 默认 4**：2 字人名（「赫萝」「艾凡」）在小说原文里本来就到处出现，
  用它们做 forbidden 会 100% 误报。真正的泄漏信号通常是**标签+理由的长串**，
  例如「叙述给神态配的字幕式引号」（11 字）。
- **allowed_context** 是必要逃生门：原文引用合法，但"答案区"不合法。
  allowed_context 里的字符串命中不算泄漏。
"""
from __future__ import annotations

import re

__all__ = ["prompt_leak_check", "leaks_detail", "LABEL_REASON_SEPARATORS"]

# 常见"答案/理由"分隔符：用于把 forbidden 拆成更细的片段检查
LABEL_REASON_SEPARATORS = ("|", "：", ":", "→", "—", "=", "；", ";", "\t")


def _segments(s: str, min_len: int) -> list[str]:
    """把 forbidden 字符串按分隔符**递归**拆成片段，只保留够长的。

    动机：forbidden 常常是一整行 `D14|原标签=罗伦斯|新标签=无人称引语|A的理由=叙述给神态配的字幕式引号`，
    整行几乎不可能在 prompt 里原样出现，但其中**理由那一段**会。
    必须递归拆：先按 `|` 拆，再对每段按 `=` 拆，才能得到 `叙述给神态配的字幕式引号`。
    """
    s = s.strip()
    frags = {s}
    changed = True
    while changed:
        changed = False
        for cur in list(frags):
            for sep in LABEL_REASON_SEPARATORS:
                if sep in cur:
                    for c in re.split(re.escape(sep), cur):
                        c = c.strip()
                        if c and c not in frags:
                            frags.add(c)
                            changed = True
    return [f for f in frags if len(f) >= min_len]


def prompt_leak_check(
    prompt: str,
    forbidden: list[str],
    *,
    min_len: int = 4,
    allowed_context: list[str] | None = None,
    keep_short: bool = False,
) -> list[str]:
    """返回命中的泄漏片段列表（空 = 干净）。

    Args:
        prompt: 待检查的完整 prompt（system + user 拼好的最终字符串）。
        forbidden: 不该出现的字符串（被审方的标签、理由、答案）。
            会按 `|`/`→`/`：` 等分隔符拆成片段分别检查，因为整行很少原样命中。
        min_len: 片段最小长度，默认 4。小于它的片段跳过，避免「甲」「乙」
            以及 2 字人名（「赫萝」）导致全量误报。设 `keep_short=True` 可关闭。
        allowed_context: 允许出现的区域字符串（如原文引用的行）。先与 prompt
            做差集（把这些区域替换成占位符）再检查。
        keep_short: True 时不按 min_len 过滤（仅用于调试）。

    Returns:
        命中的片段列表，按出现顺序去重。空列表表示干净。
    """
    if not prompt:
        return []

    # 1. 屏蔽白名单区域：原文引用合法，先把它们挖掉
    masked = prompt
    if allowed_context:
        for ctx in allowed_context:
            if ctx and ctx in masked:
                masked = masked.replace(ctx, "\x00" * len(ctx))

    hits: list[str] = []
    seen: set[str] = set()
    for item in forbidden:
        if not item:
            continue
        # 长片段优先：整行能命中的话，短片段都是它的子串，不必重复报
        frags = sorted(_segments(item, 1 if keep_short else min_len), key=len, reverse=True)
        for frag in frags:
            if frag in seen:
                continue
            # 已是某个已命中长片段的子串 → 不重复报（避免一次泄漏拆成多份碎片）
            if any(frag in h for h in hits):
                seen.add(frag)
                continue
            if frag in masked:
                hits.append(frag)
                seen.add(frag)
    return hits


def leaks_detail(prompt: str, forbidden: list[str], **kw) -> list[dict]:
    """比 prompt_leak_check 更详细：返回每个命中的位置与上下文。

    用于报告和人工定位，不适合放到热路径。
    """
    hits = prompt_leak_check(prompt, forbidden, **kw)
    out = []
    for h in hits:
        idx = prompt.find(h)
        lo = max(0, idx - 40)
        out.append({
            "fragment": h,
            "count": prompt.count(h),
            "at": idx,
            "context": prompt[lo:idx + len(h) + 40].replace("\n", "⏎"),
        })
    return out
