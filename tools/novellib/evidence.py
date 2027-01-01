"""可验证判定器（独立包）：把"判断"从模型的结论移到对证据的程序校验。

适用场景（三环共用）
--------------------
任何"模型要判断某条文本属于 X 类还是 Y 类"的任务，都有同一个失败模式：
**模型会给结论但不给依据**，并且会用套话绕过任何自然语言规则。

实测反例（二环 ABC 的 A 阶段）：
    D274|无人称引语|被当作罗伦斯嘀咕引述的句子
理由里已经写了"罗伦斯嘀咕"，结论却是无人称。
把规则写成"出现嘀咕就必须归人"也没用 —— 模型改用"被当作 X 引述"这个句式绕过。

解法：强制模型输出**证据类型 + 证据原文片段**，由程序校验证据。
    D编号|判定|证据类型|证据片段

三处校验（按领域可配置）
  1. 证据片段必须在原文里**逐字找到** → 拦编造
  2. 证据里出现「主体名 + 动作动词」但结论是"无主体" → 拦自相矛盾
  3. 证据类型必须在封闭枚举内 → 拦自创

实测效果（离线干跑，不调模型）：坏改动拦截率 100%，净收益从 −33 条改善到 0 条。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["Domain", "Verdict", "Verifier", "parse_evidence_line", "DIALOGUE_DOMAIN"]


@dataclass
class Domain:
    """一个领域的判定配置。三环各自定义自己的 Domain。"""
    name: str
    # 封闭证据类型枚举
    evidence_types: tuple[str, ...]
    # "无主体 / 非对话"这类负面结论的标签
    negative_labels: tuple[str, ...]
    # 主体名 + 动作动词 → 若结论是负面，则自相矛盾
    agent_verbs: tuple[str, ...]
    # 动作动词（不含主体，用于环境声类校验）
    # 元语言标记：出现这些时判负面是合法的
    meta_markers: tuple[str, ...] = ()
    # 拟声/拟态表：引号内是这类内容时，判负面合法（即使证据有主体名）
    onomatopoeia: tuple[str, ...] = ()
    # 句法提示词：出现这些说明是语句不是声响
    sentence_hints: tuple[str, ...] = ()
    # 负面结论的合法证据类型（其余类型 + 负面结论 = 自相矛盾）
    negative_ok_evidence: tuple[str, ...] = ()
    # 神态字幕关键词：引号含这些 + 证据点名主体 → 必须归主体
    caption_hints: tuple[str, ...] = ()

    def is_negative(self, label: str) -> bool:
        return (label or "").strip() in self.negative_labels


DIALOGUE_DOMAIN = Domain(
    name="dialogue",  # 二环：判断这句是谁说的 / 还是无人称
    evidence_types=("发声动作", "心想", "引用非对话", "环境声", "无直接证据"),
    negative_labels=("无人称引语", "非人物", "非人物发声"),
    agent_verbs=("说道", "说", "道", "问道", "问", "回答", "答道", "答", "嘀咕",
                 "喃喃", "喊", "叫", "嚷", "嘟囔", "开口", "接着说", "插嘴",
                 "低声", "轻声", "怒吼", "感叹"),
    meta_markers=("这句", "这两个字", "这个称呼", "所谓", "名为", "形容",
                  "说法", "写着", "称作", "叫做"),
    onomatopoeia=("叩", "咚", "啪", "唰", "砰", "哗", "沙", "咕", "呼啊", "嗷呜",
                  "呜", "啊", "咦", "嗯", "唔", "哈", "呵", "唉", "哎呀", "哇",
                  "啪嗒", "咔嚓", "咻", "锵", "叮", "当", "轰", "嗒", "滋", "嘶",
                  "咔", "嘎"),
    sentence_hints=("的", "了", "吗", "呢", "吧", "我", "你", "他", "她", "不", "是"),
    negative_ok_evidence=("引用非对话", "环境声", "无直接证据"),
    caption_hints=("一副", "表情", "眼神", "模样", "仿佛", "般", "似的"),
)

# 一环：判断这个引号/这段叙述是不是对话
BRACKET_DOMAIN = Domain(
    name="bracket",
    evidence_types=("显式引述", "直接对白", "旁白吞并", "非对话", "无证据"),
    negative_labels=("非对话",),
    agent_verbs=("说", "道", "念", "喊", "叫", "问", "答", "写道", "注明",
                 "标注", "题为", "名为"),
    meta_markers=("所谓", "写道", "注明", "名为", "题为", "简称", "又称"),
    onomatopoeia=DIALOGUE_DOMAIN.onomatopoeia,
    sentence_hints=DIALOGUE_DOMAIN.sentence_hints,
    negative_ok_evidence=("非对话", "无证据"),
)


@dataclass
class Verdict:
    accept: bool
    reason: str = ""
    rule: str = ""


class Verifier:
    """按 Domain 配置校验证据。"""

    def __init__(self, domain: Domain, names: list[str]) -> None:
        self.domain = domain
        self.names = [n for n in names if n]
        self._name_re = self._build_name_re()

    def _build_name_re(self) -> re.Pattern:
        if not self.names:
            return re.compile(r"__never__")
        alt = "|".join(re.escape(n) for n in
                       sorted(self.names, key=len, reverse=True))
        return re.compile(rf"(?:{alt})")

    def looks_like_sound(self, quote: str) -> bool:
        q = (quote or "").strip().strip("「」『』\"'").strip()
        if not q:
            return False
        if len(q) <= 3 and not any(h in q for h in self.domain.sentence_hints):
            return True
        if len(q) <= 6 and any(q.startswith(o) for o in self.domain.onomatopoeia):
            return True
        return False

    def is_caption(self, quote: str) -> bool:
        q = quote or ""
        return any(k in q for k in self.domain.caption_hints)

    def _name_plus_verb(self, span: str) -> str | None:
        for m in self._name_re.finditer(span):
            rest = span[m.end(): m.end() + 12]
            for v in self.domain.agent_verbs:
                if rest.startswith(v):
                    return m.group(0)
        return None

    def _has_name(self, span: str) -> str | None:
        m = self._name_re.search(span)
        return m.group(0) if m else None

    def verify(self, label: str, evidence_type: str, span: str,
               full_text: str, quote: str = "") -> Verdict:
        d = self.domain
        ev = (evidence_type or "").strip()
        sp = (span or "").strip()
        lab = (label or "").strip()

        # V5 证据类型合法性
        if ev not in d.evidence_types:
            return Verdict(False, f"证据类型不在枚举内：{ev!r}", "V5")

        # V4 证据真实性
        if ev not in ("无直接证据", "无证据"):
            core = sp.replace("…", "").replace("...", "").strip()
            if len(core) >= 4 and core not in full_text:
                return Verdict(False, f"证据片段在原文中找不到：{core[:30]!r}", "V4")

        negative = d.is_negative(lab)
        sound = self.looks_like_sound(quote)
        caption = self.is_caption(quote)

        # V1 负面结论 + 负面不允许的证据类型 → 自相矛盾
        if negative and d.negative_ok_evidence and ev not in d.negative_ok_evidence:
            return Verdict(False,
                           f"判「{lab}」但证据类型是「{ev}」，自相矛盾", "V1")

        # V2 核心：证据有「主体名+动作动词」，却判负面（拟声例外）
        if negative and not sound:
            hit = self._name_plus_verb(sp)
            if hit:
                return Verdict(False, f"证据写明「{hit} 动作」，却判「{lab}」", "V2")

        # V2b 神态字幕：引号是语句 + 证据点名主体 → 必须归主体
        if negative and caption and not sound:
            hn = self._has_name(sp)
            if hn:
                return Verdict(False,
                               f"引号是神态字幕且证据点名「{hn}」，应归主体", "V2b")

        # V6 判了具体主体，但证据是"无证据" → 不可采信
        if (not negative) and ev in ("无直接证据", "无证据"):
            return Verdict(False, f"给了「{lab}」却无直接证据，不可采信", "V6")

        return Verdict(True, "", "")


def parse_evidence_line(parts: list[str]
                        ) -> tuple[str, str, str, str] | None:
    """解析 `编号|判定|证据类型|证据片段`。返回 (编号, 判定, 类型, 片段)。"""
    if len(parts) < 4:
        return None
    return parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
