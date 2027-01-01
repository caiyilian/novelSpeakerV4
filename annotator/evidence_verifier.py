"""可验证判定器：把"这句是不是台词"的判断，从模型的**结论**转移到对**证据**的程序校验。

背景（2027-01-01 二次事故）
--------------------------
修好规则矛盾后，A 的「人名→无人称」精确率只从 11.4% 提到 18.9%。原因不是规则不够严，
而是模型把规则**形式化套用**：

    D274|无人称引语|被当作罗伦斯嘀咕引述的句子
    D310|无人称引语|被当作罗伦斯回答引述的句子
    D101|无人称引语|被当作赫萝表情引述的句子

理由里已经写出了说话人（"罗伦斯嘀咕"、"罗伦斯回答"），结论却是无人称。
我写的硬规则「原文出现嘀咕/回答就必须归人」被"被当作X引述"这个套话完全绕过。

结论：**"是否台词"的判定不能交给模型的结论。** 必须让它交证据，由程序校验证据。
这与 rStar（判别器做可验证判定，不做"你找找哪里错"）和 novel2audiobook
（evidence ∈ {label, vocative, action, pronoun, none} + 正则回验 span）的做法一致。

设计
----
A 的每条输出改为四段：

    D编号|新标签|证据类型|证据原文片段

证据类型（封闭枚举，不许自创）：
    发声动作   —— 「X 说/道/问/回答/嘀咕/喃喃/喊/叫」这类
    心想       —— 「X 心想/暗自/脑海里/心中」
    引用非对话 —— 元语言标记（这句/所谓/名为/形容）
    环境声     —— 拟声、物体声、动物声
    无直接证据 —— 找不到任何依据

校验规则（任一不通过 → 拒绝该改动，保留原标注）：
    V1 新标签判无人称，但证据类型是「发声动作」或「心想」  → 拒绝
    V2 证据片段里出现「角色名 + 说话动词」，但新标签是无人称 → 拒绝
    V3 证据类型是「环境声」，但证据片段含角色名 + 说话动词   → 拒绝
    V4 证据片段在原文里找不到（不是逐字摘录）              → 拒绝
    V5 证据类型不在枚举里                                → 拒绝

V2 和 V4 是核心：前者堵住自相矛盾，后者堵住编造证据。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

UNPERSON = "无人称引语"

EVIDENCE_TYPES = ("发声动作", "心想", "引用非对话", "环境声", "无直接证据")

SPEECH_VERBS = ("说道", "说", "道", "问道", "问", "回答", "答道", "答", "嘀咕",
                "喃喃", "喊", "叫", "嚷", "嘟囔", "开口", "接着说", "插嘴",
                "低声", "轻声", "怒吼", "感叹")
THINK_VERBS = ("心想", "心中", "心里", "脑海里", "暗自", "默默想")

# 拟声/拟态词：引号内是这类内容时，即使证据里有角色名，判无人称也合法
ONOMATOPOEIA = (
    "叩", "咚", "啪", "唰", "砰", "哗", "沙", "咕", "呼啊", "嗷呜", "呜", "啊",
    "咦", "嗯", "唔", "哈", "呵", "唉", "哎呀", "哇", "啪嗒", "咔嚓", "咻",
    "咚", "锵", "叮", "当", "轰", "嗒", "滋", "嘶", "咔", "嘎",
)

# 元语言标记：这些出现时判无人称是合法的
META_MARKERS = ("这句", "这两个字", "这个称呼", "所谓", "名为", "形容",
                "说法", "写着", "称作", "叫做")

# 引号内出现这些，说明是"语句"而不是"声响"
SENTENCE_HINTS = ("的", "了", "吗", "呢", "吧", "我", "你", "他", "她", "不", "是")


def looks_like_sound(quote: str) -> bool:
    """引号内容是拟声/拟态词还是语句。

    判据：短（≤6 字）且命中拟声表，或极短（≤3 字）无句法成分。
    这里刻意保守 —— 宁可漏判拟声（要求它归人），不要误判语句为拟声。
    """
    q = (quote or "").strip().strip("「」『』").strip()
    if not q:
        return False
    if len(q) <= 3 and not any(h in q for h in SENTENCE_HINTS):
        return True
    if len(q) <= 6 and any(q.startswith(o) for o in ONOMATOPOEIA):
        return True
    return False


def is_honorific_caption(quote: str) -> bool:
    """引号内容是否是"神态字幕"——即『一副「X」的表情』这类，里面套了完整语句。"""
    q = (quote or "")
    return any(k in q for k in ("一副", "表情", "眼神", "模样", "仿佛", "般", "似的"))


def _name_pattern(names: list[str]) -> re.Pattern:
    if not names:
        return re.compile(r"__never__")
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?:{alt})")


def _has_name_plus_verb(span: str, names: list[str]) -> str | None:
    """span 里是否出现「角色名 ... 说话动词」的组合。返回命中的角色名。"""
    pat = _name_pattern(names)
    for m in pat.finditer(span):
        rest = span[m.end(): m.end() + 12]
        for v in SPEECH_VERBS:
            if rest.startswith(v):
                return m.group(0)
    return None


def _has_name(span: str, names: list[str]) -> str | None:
    m = _name_pattern(names).search(span)
    return m.group(0) if m else None


@dataclass
class Verdict:
    accept: bool
    reason: str = ""


def verify(
    d: int,
    new_label: str,
    evidence_type: str,
    span: str,
    full_text: str,
    names: list[str],
    orig_label: str = "",
    quote: str = "",
) -> Verdict:
    """校验一条改动。accept=False 时调用方必须保留 orig_label。

    quote 是引号内的原文内容 —— 这是判"该不该是无人称"的关键维度：
    引号装的是拟声词 → 判无人称合法；装的是完整语句且证据点名了角色 → 必须归人。
    """
    ev = (evidence_type or "").strip()
    sp = (span or "").strip()
    lab = (new_label or "").strip()

    # V5 证据类型合法性
    if ev not in EVIDENCE_TYPES:
        return Verdict(False, f"证据类型不在枚举内：{ev!r}")

    # V4 证据真实性：span 必须能在原文里找到（允许省略号截断）
    if ev != "无直接证据":
        core = sp.replace("…", "").replace("...", "").strip()
        if len(core) >= 4 and core not in full_text:
            return Verdict(False, f"证据片段在原文中找不到：{core[:30]!r}")

    is_unperson = lab == UNPERSON
    sound = looks_like_sound(quote)
    caption = is_honorific_caption(quote)

    # V1 自相矛盾：判无人称却说依据是发声/心想
    if is_unperson and ev in ("发声动作", "心想"):
        return Verdict(False, "判无人称但依据是发声动作/心想，自相矛盾")

    # V2 核心：证据里有「角色名+说话动词」，却判无人称（拟声例外）
    if is_unperson and not sound:
        hit = _has_name_plus_verb(sp, names)
        if hit:
            return Verdict(False, f"证据写明「{hit} 说话」，却判无人称")

    # V2b 神态字幕：引号里是语句 + 证据点名了角色 → 必须归人
    if is_unperson and caption and not sound:
        hitname = _has_name(sp, names)
        if hitname:
            return Verdict(False, f"引号是神态字幕且证据点名「{hitname}」，应归人")

    # V3 环境声但证据里有人说话（拟声例外）
    if ev == "环境声" and is_unperson and not sound:
        hit = _has_name_plus_verb(sp, names)
        if hit:
            return Verdict(False, f"标为环境声，但证据含「{hit} 说话」")

    # 反过来：判了人，但证据类型是「无直接证据」→ 不可采信
    if (not is_unperson) and ev == "无直接证据":
        return Verdict(False, "给了人名却无直接证据，不可采信")

    return Verdict(True, "")


def parse_evidence_line(parts: list[str]) -> tuple[int, str, str, str] | None:
    """解析 `D编号|新标签|证据类型|证据片段`。返回 None 表示格式不合。"""
    if len(parts) < 4:
        return None
    if not parts[0].upper().startswith("D"):
        return None
    try:
        d = int(parts[0][1:])
    except ValueError:
        return None
    return d, parts[1].strip(), parts[2].strip(), parts[3].strip()
