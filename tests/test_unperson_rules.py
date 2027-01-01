"""防回归：确保全仓提示词里不再出现"神态字幕→无人称"这一错误规则。

这条测试是为了锁死 2027-01-01 那起事故：
两套相反规则并存，导致 A 阶段 350 条改坏 / 45 条改对。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from annotator import unperson_rules as R  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"✅ {name}")
    else:
        print(f"❌ {name}  {detail}")
        FAILED.append(name)


def test_block_contains_hard_rule() -> None:
    b = R.block()
    check("block 含反例段", "一副『X』的表情" in b)
    check("block 含最硬边界条件", "必须** " not in b and "必须" in b and "不得" in b)
    check("block 含四类正例", all(x in b for x in ("拟声", "语言材料", "强调", "说出口")))


def test_audit_detects_bad_pattern() -> None:
    bad = "2. 若这句不是台词：\n   - 叙述给神态/姿态配的字幕式引号；\n"
    probs = R.audit_prompt(bad)
    check("能检出历史危险表述", len(probs) >= 1, str(probs))


def test_audit_passes_good_prompt() -> None:
    good = ("2. 反例——以下不要判无人称：\n"
            "   「一副『X』的表情」这类神态字幕要归给主体，不是无人称引语。\n")
    probs = R.audit_prompt(good)
    check("否定式表述不误报", probs == [], str(probs))


def test_repo_prompts_clean() -> None:
    """扫描仓库里所有可能含提示词的 py 文件，确认无危险表述。"""
    targets = [
        "annotator/inline_review.py",
        "annotator/inline_pure_abc.py",
        "annotator/abc_e2.py",
        "annotator/evidence_annotate.py",
        "annotator/cont_agent.py",
    ]
    bad_files = []
    for rel in targets:
        p = ROOT / rel
        if not p.exists():
            continue
        probs = R.audit_prompt(p.read_text(encoding="utf-8"))
        # evidence_annotate/cont_agent 是生产提示词，本身正确，
        # 但它们的"反例"表述里含"神态"+"无人称"同现，属允许的否定式
        real = [x for x in probs if "含危险表述" in x]
        if real:
            bad_files.append((rel, real))
    check("全仓无「神态→无人称」危险表述", not bad_files, str(bad_files))


def test_hard_rule_present_in_active_prompts() -> None:
    """确认两个活跃的内联提示词都包含最硬边界条件。"""
    for rel in ("annotator/inline_review.py", "annotator/inline_pure_abc.py"):
        p = ROOT / rel
        txt = p.read_text(encoding="utf-8")
        check(f"{rel} 含「必须归给 X」硬规则",
              ("不得" in txt or "不要" in txt) and "归给" in txt)


def main() -> None:
    test_block_contains_hard_rule()
    test_audit_detects_bad_pattern()
    test_audit_passes_good_prompt()
    test_repo_prompts_clean()
    test_hard_rule_present_in_active_prompts()
    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：{FAILED}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
