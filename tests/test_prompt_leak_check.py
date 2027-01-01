"""prompt_leak_check 的测试：用二环真实的三次泄漏样本锁定行为。

最重要的一条：E3 曾把**起点标签**内联进上下文，等于告诉仲裁"周围全是甲的答案"，
仲裁 19/20 全选「甲」。这个测试用那次真实泄漏的 prompt 形态锁定检出能力。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.novellib.prompts import (  # noqa: E402
    leaks_detail, prompt_leak_check,
)

FAILED: list[str] = []
PASSED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")


# ---------------------------------------------------------------- 用例 1 --
# 真泄漏：E2 把 A 的改动理由一起给了 B，B 逐字抄
print("\n[用例1] E2 真实泄漏：A 的理由出现在给 B 的 prompt 里")
A_REASON = "叙述给神态配的字幕式引号"
prompt_e2 = (
    "【待审清单】共 2 条：\n"
    f"D14|原标签=罗伦斯|新标签=无人称引语|A的理由={A_REASON}\n"
    f"D101|原标签=赫萝|新标签=无人称引语|A的理由={A_REASON}\n"
)
hits = prompt_leak_check(prompt_e2, forbidden=[A_REASON])
check("A 的理由被检出", hits == [A_REASON], f"hits={hits}")

# 整行形式的 forbidden 也能检出：整行原样在 prompt 里 → 报整行
line = f"D14|原标签=罗伦斯|新标签=无人称引语|A的理由={A_REASON}"
hits2 = prompt_leak_check(prompt_e2, forbidden=[line], min_len=4)
check("整行 forbidden 原样命中时报整行", line in hits2, f"hits={hits2}")
check("整行命中时不重复报碎片", len(hits2) == 1, f"hits={hits2}")

# 若整行只有一半出现在 prompt 里（拆分后才能匹配），仍应检出理由段
prompt_partial = f"D14|新标签=无人称引语|A的理由={A_REASON}"
full_line = "D14|原标签=罗伦斯|新标签=无人称引语|A的理由=" + A_REASON
hits2b = prompt_leak_check(prompt_partial, forbidden=[full_line], min_len=4)
check("整行不全时拆片段仍能检出理由",
      any(A_REASON in h for h in hits2b), f"hits={hits2b}")
# 命中数应受控：一次泄漏不该报成十几个碎片（长片段优先 + 子串去重）
check("碎片数量受控（<=3）", len(hits2b) <= 3, f"hits={hits2b}")

# ---------------------------------------------------------------- 用例 2 --
# 真泄漏：E3 把起点标签内联进上下文
print("\n[用例2] E3 真实泄漏：起点标签被内联进上下文")
prompt_e3_leaky = (
    "========== D260 ==========\n"
    "选项甲 = 伊玛\n选项乙 = 无人称引语\n"
    "L713: 伊玛「咚」地一声，用拳头重重搘了一下桌面<D260|伊玛>\n"
    "L714: 伊玛继续说：「然后……」<D261|伊玛>\n"
)
# 这里的泄漏信号是"<Dxx|标签>"这种内联标注格式
leak_tag = "<D261|伊玛>"
hits3 = prompt_leak_check(prompt_e3_leaky, forbidden=[leak_tag], min_len=4)
check("内联标注被检出", leak_tag in hits3, f"hits={hits3}")

# 干净版（E3 修正后只给原文）不应命中
prompt_e3_clean = prompt_e3_leaky.replace(f"{leak_tag}", "")
hits4 = prompt_leak_check(prompt_e3_clean, forbidden=[leak_tag], min_len=4)
check("干净 prompt 不误报", hits4 == [], f"hits={hits4}")

# ---------------------------------------------------------------- 用例 3 --
# 短字符串不误报：2 字人名在原文里本来就到处是
print("\n[用例3] 短字符串不误报（min_len=4）")
prompt_novel = (
    "L1016: 艾凡继续说：「那也是一段美好回忆」\n"
    "L1017: 赫萝回答：「当然啦。」\n"
)
# 「赫萝」2 字 < min_len=4 → 即使出现也不报
hits5 = prompt_leak_check(prompt_novel, forbidden=["赫萝", "艾凡"], min_len=4)
check("2 字人名不误报", hits5 == [], f"hits={hits5}")

# 但同一字符串设 min_len=2 时应检出，证明不是靠"永远不报"通过
hits6 = prompt_leak_check(prompt_novel, forbidden=["赫萝"], min_len=2)
check("min_len=2 时能检出（证明检查真的在工作）", "赫萝" in hits6, f"hits={hits6}")

# 「甲」「乙」这类单字选项也不能误报
hits7 = prompt_leak_check("选项甲 / 选项乙\nD1|甲|理由", forbidden=["甲", "乙"], min_len=4)
check("单字选项不误报", hits7 == [], f"hits={hits7}")

# ---------------------------------------------------------------- 用例 4 --
# 白名单生效：原文引用合法，答案区不合法
print("\n[用例4] allowed_context 白名单生效")
LONG_REASON = "被当作语言材料谈论的词句"
# 这一段是原文里本来就有的句子（合法引用）
CTX = f"L135: 所谓「生意」，{LONG_REASON}，不是当场说出的台词。"

# (a) prompt 只含原文引用 → 不传白名单会误报；传白名单则不报
prompt_ctx_only = CTX + "\n（以上为原文）"
h0 = prompt_leak_check(prompt_ctx_only, forbidden=[LONG_REASON])
check("只含原文时，无白名单会误报（说明检查在工作）", LONG_REASON in h0, f"hits={h0}")
h2 = prompt_leak_check(prompt_ctx_only, forbidden=[LONG_REASON], allowed_context=[CTX])
check("白名单屏蔽原文行后不报", h2 == [], f"hits={h2}")

# (b) prompt 含原文行 + 答案区泄漏 → 屏蔽原文后，答案区仍应被抓到
prompt_mixed = CTX + "\nD135|新标签=无人称引语|理由=" + LONG_REASON
h3 = prompt_leak_check(prompt_mixed, forbidden=[LONG_REASON], allowed_context=[CTX])
check("答案区泄漏在屏蔽原文后仍被抓到", LONG_REASON in h3, f"hits={h3}")

# ---------------------------------------------------------------- 用例 5 --
# leaks_detail 给出定位信息
print("\n[用例5] leaks_detail 返回位置与上下文")
det = leaks_detail(prompt_e2, forbidden=[A_REASON])
check("detail 非空", len(det) == 1, f"detail={det}")
if det:
    check("detail 含 count=2", det[0]["count"] == 2, f"count={det[0]['count']}")
    check("detail 含 context", bool(det[0]["context"]))

# ---------------------------------------------------------------- 用例 6 --
# 空输入与空 forbidden 的边界
print("\n[用例6] 边界")
check("空 prompt 返回空", prompt_leak_check("", forbidden=["随便什么理由"]) == [])
check("空 forbidden 返回空", prompt_leak_check("任何 prompt", forbidden=[]) == [])

# ---------------------------------------------------------------- 用例 7 --
# 纯函数级：_segments 必须递归拆分隔符，直到片段稳定
# 这是「只拆一次就 break」那个坑的直接回归测试，不经过 prompt_leak_check，
# 因为那个坑藏在拆分器里，用端到端测试不容易定位是拆分错了还是匹配错了。
print("\n[用例7] _segments 递归拆（锁定「只拆一次」的坑）")
from tools.novellib.prompts import _segments  # noqa: E402

FULL_LINE = "D14|原标签=罗伦斯|新标签=无人称引语|A的理由=叙述给神态配的字幕式引号"
REASON = "叙述给神态配的字幕式引号"
segs = _segments(FULL_LINE, 4)
check("拆分结果包含纯理由", REASON in segs, f"segs={segs}")
check("拆分结果不含带前缀的 A的理由= 片段",
      not any(s.startswith("A的理由=") for s in segs), f"segs={segs}")
check("拆分结果不含带前缀的 新标签= 片段",
      not any(s.startswith("新标签=") for s in segs), f"segs={segs}")
check("仍保留整行（长片段优先用得上）", FULL_LINE in segs, f"segs={segs}")
# 反向证明：若只拆一层（|），就会出现 "A的理由=叙述给神态配的字幕式引号"
one_layer = [c.strip() for c in FULL_LINE.split("|")]
check("对照：只拆一层的中间产物确实带前缀（说明该回归测试有意义）",
      any(s.startswith("A理由=") or s.startswith("A的理由=") for s in one_layer),
      f"one_layer={one_layer}")

# ---------------------------------------------------------------- 汇总 --
print(f"\n{'='*50}\n{PASSED} passed, {len(FAILED)} failed")
if FAILED:
    print("失败项：")
    for f in FAILED:
        print(f"  - {f}")
    sys.exit(1)
print("全部通过")
