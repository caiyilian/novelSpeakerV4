"""evidence_verifier 的测试：用真实失败样本锁定校验器行为。

最重要的一条：A 曾输出 `D274|无人称引语|被当作罗伦斯嘀咕引述的句子`，
理由里有"罗伦斯嘀咕"却判无人称 —— 校验器必须拒绝它。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotator.evidence_verifier import (  # noqa: E402
    EVIDENCE_TYPES, UNPERSON, parse_evidence_line, verify,
)

FAILED: list[str] = []
NAMES = ["罗伦斯", "赫萝", "艾凡", "伊玛", "马贺特"]
TEXT = (
    "「这是最后一件了吧？」\n"
    "罗伦斯暗自嘀咕说：「果然没错。」\n"
    "赫萝回答：「当然啦。」\n"
    "「叩」的一声，阿洛德敲了敲门。\n"
    "所谓「生意」，就是买卖。\n"
    "「一副「早知道就不问了」的表情」罗伦斯苦笑着。\n"
)


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'✅' if cond else '❌'} {name}  {detail if not cond else ''}")
    if not cond:
        FAILED.append(name)


def test_v2_rejects_selfcontradiction() -> None:
    """真实事故样本：理由有"罗伦斯嘀咕"，结论却是无人称。"""
    v = verify(274, UNPERSON, "发声动作", "罗伦斯暗自嘀咕", TEXT, NAMES)
    check("V2 拒绝「罗伦斯嘀咕→无人称」", not v.accept, v.reason)

    v2 = verify(310, UNPERSON, "发声动作", "罗伦斯回答", TEXT, NAMES)
    check("V2 拒绝「罗伦斯回答→无人称」", not v2.accept, v2.reason)


def test_v2_rejects_expression_case() -> None:
    """A 曾把「一副『早知道』的表情」判无人称，答案是人名。"""
    v = verify(101, UNPERSON, "引用非对话", "罗伦斯苦笑着", TEXT, NAMES, quote="一副「早知道就不问了」的表情")
    check("V2 拒绝「罗伦斯苦笑着→无人称」", not v.accept, v.reason)


def test_v1_rejects_speech_evidence_for_unperson() -> None:
    v = verify(1, UNPERSON, "发声动作", "赫萝", TEXT, NAMES)
    check("V1 判无人称+发声动作证据 → 拒绝", not v.accept, v.reason)


def test_v3_rejects_env_for_person_speech() -> None:
    v = verify(2, UNPERSON, "环境声", "罗伦斯回答", TEXT, NAMES)
    check("V3 环境声但证据有人说话 → 拒绝", not v.accept, v.reason)


def test_v4_rejects_fake_span() -> None:
    v = verify(3, UNPERSON, "环境声", "完全不存在的一段原文内容", TEXT, NAMES)
    check("V4 证据片段不在原文 → 拒绝", not v.accept, v.reason)


def test_v5_rejects_bad_evidence_type() -> None:
    v = verify(4, UNPERSON, "我觉得像", "罗伦斯", TEXT, NAMES)
    check("V5 证据类型不在枚举 → 拒绝", not v.accept, v.reason)


def test_accepts_legit_unperson() -> None:
    """合法的无人称：物体声，且证据里没有人说话。"""
    v = verify(5, UNPERSON, "环境声", "「叩」的一声", TEXT, NAMES)
    check("合法的物体声无人称 → 通过", v.accept, v.reason)

    v2 = verify(6, UNPERSON, "引用非对话", "所谓「生意」，就是买卖", TEXT, NAMES)
    check("合法的元语言无人称 → 通过", v2.accept, v2.reason)


def test_rejects_person_without_evidence() -> None:
    v = verify(7, "赫萝", "无直接证据", "无", TEXT, NAMES)
    check("给人名但无证据 → 拒绝", not v.accept, v.reason)


def test_accepts_person_with_speech_evidence() -> None:
    v = verify(8, "赫萝", "发声动作", "赫萝回答", TEXT, NAMES)
    check("给人名且有发声证据 → 通过", v.accept, v.reason)


def test_parse_line() -> None:
    got = parse_evidence_line(["D274", "无人称引语", "发声动作", "罗伦斯嘀咕"])
    check("四段格式解析成功", got == (274, "无人称引语", "发声动作", "罗伦斯嘀咕"), str(got))
    check("三段格式 → None", parse_evidence_line(["D1", "赫萝", "x"]) is None)
    check("非 D 开头 → None", parse_evidence_line(["X1", "赫萝", "a", "b"]) is None)


def test_evidence_types_enum() -> None:
    check("证据类型是 5 类封闭枚举", len(EVIDENCE_TYPES) == 5, str(EVIDENCE_TYPES))


def main() -> None:
    for fn in (
        test_v2_rejects_selfcontradiction,
        test_v2_rejects_expression_case,
        test_v1_rejects_speech_evidence_for_unperson,
        test_v3_rejects_env_for_person_speech,
        test_v4_rejects_fake_span,
        test_v5_rejects_bad_evidence_type,
        test_accepts_legit_unperson,
        test_rejects_person_without_evidence,
        test_accepts_person_with_speech_evidence,
        test_parse_line,
        test_evidence_types_enum,
    ):
        fn()
    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：{FAILED}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
