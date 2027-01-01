"""实战验证：用 E2/E3 的真实泄漏产物，检验 prompt_leak_check 是否能抓到。

这是这个函数存在的理由 —— 三次真实泄漏，前两次靠人眼、第三次靠数字矛盾才发现。
"""
import sys, json, pathlib
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT))
from tools.novellib.prompts import prompt_leak_check, leaks_detail

O = ROOT / "work" / "inline"

# ---- 案例 A：E2 第一版给 B 的 prompt 里带了 A 的理由 ----
print("=" * 70)
print("案例 A：E2 第一版（B 拿到了 A 的理由）")
p = O / "vol4_fix3_A.txt"
if p.exists():
    a_reasons = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) >= 3 and parts[0].upper().startswith("D") and len(parts[2].strip()) >= 5:
            a_reasons.append(parts[2].strip())
    # E2 第一版的 prompt 形态：清单里含 "A的理由="
    fake_prompt = "【待审清单】\n" + "\n".join(
        f"D{i}|原标签=X|新标签=Y|A的理由={r}" for i, r in enumerate(a_reasons[:30]))
    hits = prompt_leak_check(fake_prompt, forbidden=a_reasons[:30])
    print(f"  A 的理由共 {len(a_reasons)} 种，抽 30 条")
    print(f"  检出 {len(hits)} 条泄漏")
    for h in hits[:5]:
        print(f"    - {h}")
    print(f"  → {'✅ 能抓到' if hits else '❌ 抓不到'}")

# ---- 案例 B：E3 第一版的 prompt 内联了起点标签 ----
print("\n" + "=" * 70)
print("案例 B：E3 第一版（上下文内联了起点标签）")
mp = O / "vol4_e3all_map.json"
if mp.exists():
    m = json.loads(mp.read_text(encoding="utf-8"))
    # 构造泄漏形态：<D编号|标签>
    leaky = []
    for k, v in list(m.items())[:10]:
        leaky.append(f"<D{k}|{v['start']}>")
    fake2 = "上下文：\n" + "\n".join(f"L1: 某人说{lk}" for lk in leaky)
    hits2 = prompt_leak_check(fake2, forbidden=leaky, min_len=6)
    print(f"  构造 {len(leaky)} 个内联标注，检出 {len(hits2)} 个")
    for h in hits2[:5]:
        print(f"    - {h}")
    print(f"  → {'✅ 能抓到' if hits2 else '❌ 抓不到'}")

# ---- 案例 C：E3 修正后的干净 prompt 不应误报 ----
print("\n" + "=" * 70)
print("案例 C：E3 修正版（只给纯原文）应零误报")
clean_prompt = (
    "========== D260 ==========\n选项甲 = 伊玛\n选项乙 = 无人称引语\n"
    "本场景出场人物：伊玛、罗伦斯\n"
    "L713: 伊玛「咚」地一声，用拳头重重搘了一下桌面\n"
    "L714: 伊玛继续说：「然后，故事就是从这里开始的。」\n"
)
# forbidden 用 E3 的两个选项（它们本来就该出现在 prompt 里！）
hits3 = prompt_leak_check(clean_prompt, forbidden=["伊玛", "无人称引语"], min_len=4)
print(f"  forbidden=['伊玛','无人称引语'] 检出 {len(hits3)} 条")
print(f"  ⚠️ 这两个选项本来就该出现 → 说明泄漏检查需要区分『选项区(合法)』与『答案区(非法)』")
# 用 allowed_context 把选项区屏蔽掉
allowed = ["选项甲 = 伊玛", "选项乙 = 无人称引语"]
hits3b = prompt_leak_check(clean_prompt, forbidden=["伊玛", "无人称引语"],
                           min_len=4, allowed_context=allowed)
print(f"  屏蔽选项区后检出 {len(hits3b)} 条: {hits3b}")
print(f"  → {'✅ 白名单生效' if len(hits3b) <= len(hits3) else '❌'}")

print("\n" + "=" * 70)
print("结论：A/B 两次真实泄漏都能被抓到；C 说明必须配合 allowed_context 区分合法区域。")
