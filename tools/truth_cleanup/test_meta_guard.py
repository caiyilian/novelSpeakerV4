"""Regression check for the rewritten meta_guard (clause-local matching)."""
import sys

sys.path.insert(0, ".")
import meta_guard as mg  # noqa: E402
from dataset import ROOT, build_records, read_lines  # noqa: E402

# (vol, d, expected_is_meta, reason)
CASES = [
    (4, 103, True, "艾凡是以「小得可怜」来形容特列欧 → 被谈论"),
    (4, 565, True, "艾莉莎仿佛被「只要没摇头」这孩子般的主张支撑 → 被谈论"),
    (1, 45, True, "那可不是一句「糟糕」就能解决的事 → 被谈论"),
    (1, 174, True, "听到「出生的故乡」这句话 → 被谈论"),
    (1, 911, True, "「米隆商行」这个字眼 → 明确语言标记"),
    (1, 156, False, "「不过，没有伴手礼喔。」→ 正常台词"),
    (1, 157, False, "「……无所谓。」→ 正常台词"),
    (4, 101, False, "赫萝一副「早知道就不问了」的表情 → 神态字幕归主体"),
    (4, 144, False, "罗伦斯逃开赫萝那仿佛在说「早就看透你的心声」的眼神 → 字幕"),
    (4, 165, False, "一边喊着「村长～」→ 当场喊"),
    (4, 115, False, "被人询问「有何贵事？」→ 当场被问"),
    (4, 122, False, "还来不及询问「怎么了吗？」→ 当场"),
    (4, 156, False, "「不过，没有伴手礼喔。」（换卷4 复核）"),
    (4, 157, False, "「……无所谓。」（换卷4 复核）"),
]

cache = {}
ok = bad = 0
for v, d, expect, why in CASES:
    if v not in cache:
        path = ROOT / "data" / ("novel.txt" if v == 1 else f"volume{v}/novel.txt")
        cache[v] = (read_lines(path), {r["d"]: r for r in build_records(v)})
    lines, recs = cache[v]
    r = recs[d]
    got = mg.is_meta(r["quote"], r["line"], lines)
    flag = "OK " if got == expect else "FAIL"
    if got == expect:
        ok += 1
    else:
        bad += 1
    print(f"{flag} vol{v} D{d} expect={expect} got={got} | {why}")

print(f"\n{ok} ok, {bad} failed")
sys.exit(1 if bad else 0)
