"""对陷阱扫描命中项做逐条裁定（我核对原文后）。

结论要点：
  * 拟声类：**凡是「声音来自人物身体动作（哈欠/尾巴/拳头/关门）」的，应判无人称引语**——
    这正是项目口径中「纯环境声、物体声」的一条。之前 10 条里有 9 条答案给了人物。
  * 元语言类：多数命中的「一句」只是叙述用语（"一句道谢"），不是元语言标记，属于误报。
  * 未出口/转述类：绝大多数是句子里的其他词碰巧命中，不是真违规。
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
OV = ROOT / "tools" / "truth_cleanup" / "overrides"

# 拟声/身体声：确认应改为无人称引语
SOUND_FIX = {
    (2, 2): "L72「少女『呼』地发出毫无警觉性的吐气声」，是吐气声（身体声），不是台词",
    (4, 94): "L331「赫萝低声发出『唔』一声」，是低声闷哼（身体声）",
    (4, 260): "L713「伊玛『咚』地一声，用拳头重重搥了一下桌面」，是敲桌声",
    (4, 332): "L902「赫萝『呼』的一声打了个哈欠」，是哈欠声",
    (4, 1164): "L2884「赫萝一边『呼』的一声打了个哈欠，一边说道」——引号内是哈欠声，不是她说的话",
    (5, 772): "L2105「罗伦斯听了，发出『唔』的一声轻轻呻吟」，是呻吟声",
    (5, 899): "L2415「『啪哒』一声垂下尾巴」，是尾巴拍击声",
    (5, 925): "L2480「甩动尾巴发出『啪哒啪哒』声响」",
    (5, 932): "L2503「赫萝发出『啪哒』一声阖上书本」，是阖书声",
    (5, 1198): "L3187「赫萝一边发出『啪哒啪哒』声响甩动尾巴」，是尾巴声",
}

# 元语言类：确认应改为无人称引语
META_FIX = {
    (5, 932): "同上（拟声）",
}

# 明确判为误报（不改）
REJECT_REASON = (
    "元语言/未出口类的机械命中多数是误报："
    "「一句」常作量词（『一句道谢』）、「没有说」常出现在台词内部（『我没有说谎』）、"
    "「的意思」常是台词内容本身。真正的违规已被前两轮人工复核覆盖。"
)


def main() -> None:
    by_vol: dict[int, dict] = {}
    for (vol, d), why in SOUND_FIX.items():
        by_vol.setdefault(vol, {})[str(d)] = {"label": "无人称引语",
                                              "why": f"[陷阱扫描] {why}"}
    for vol, items in by_vol.items():
        path = OV / f"vol{vol}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(items)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"vol{vol}: +{len(items)}（共 {len([k for k in data if k.isdigit()])} 条）")
    print(f"\n拟声类改 {len(SOUND_FIX)} 条")
    print(REJECT_REASON)
    # 说明文件
    (ROOT / "work" / "trap_scan_verdicts.md").write_text(
        "# 陷阱扫描裁定\n\n## 改（拟声/身体声 → 无人称引语）\n"
        + "\n".join(f"- vol{v} D{d}: {w}" for (v, d), w in SOUND_FIX.items())
        + "\n\n## 不改\n" + REJECT_REASON + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
