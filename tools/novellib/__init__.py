"""novellib —— 三环共用的长文本 LLM 基础设施。

三环：novel_correct_v2（OCR纠错）→ novelSpeakerV4（说话人标注）→ novel-voice-cast（有声书）

    from novellib import llm, evidence

    # 长文本调用（缓存 / 限流 / 截断拦截 / 结构化修正）
    content, usage = llm.call(model, msgs, max_tokens=30000, tag="vol1-A",
                              task_key="a:vol1",
                              self_check=llm.check_no_truncation)

    # 可验证判定器（把判断从结论移到证据）
    v = evidence.Verifier(evidence.DIALOGUE_DOMAIN, names)
    verdict = v.verify(label, ev_type, span, full_text, quote)

    # prompt 泄漏检查（拦"把被审方的答案/理由喂回 prompt"）
    from novellib import prompts
    leaks = prompts.prompt_leak_check(prompt, forbidden=["叙述给神态配的字幕式引号"])
    if leaks:
        raise ValueError(f"prompt 泄漏：{leaks}")

实测容量参考（sensenova 系 1M 窗口）
    0.60–0.64 token/中文字
    单卷小说 8 万–11 万 token（占窗口 8–11%）
    全书 5 卷约 47 万 token

三环各自调用 configure() 指定自己的缓存与日志目录，避免互相覆盖。
"""
from __future__ import annotations

from . import evidence, llm, prompts

__version__ = "0.2.0"
__all__ = ["llm", "evidence", "prompts"]
