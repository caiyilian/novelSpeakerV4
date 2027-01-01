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
    # 这些证据类型**要求证据里真的含动作动词**（V7）。
    # 一环实测的坑：模型可以随便贴「旁白吞并」来免疫 V2，因为该标签被当作"支持是对话"。
    evidence_requires_verb: tuple[str, ...] = ()

    def is_negative(self, label: str) -> bool:
        return (label or "").strip() in self.negative_labels


DIALOGUE_DOMAIN = Domain(
    name="dialogue",  # 二环：判断这句是谁说的 / 还是无人称
    evidence_types=("发声动作", "心想", "引用非对话", "环境声", "无直接证据"),
    negative_labels=("无人称引语", "非人物", "非人物发声"),
    # 动词表由一环（novel_correct_v2）实测回灌：12 → 43。
    # V2 全靠这张表，缺一个词就拦不住 —— 一环实测「开口/接着说/央求」等都会漏。
    agent_verbs=("说道", "说", "道", "问道", "问", "回答", "答道", "答", "嘀咕",
                 "喃喃", "喊", "叫", "嚷", "嘟囔", "开口", "接着说", "继续说",
                 "插嘴", "低声", "轻声", "怒吼", "感叹", "反问", "应道", "自语",
                 "吩咐", "命令", "央求", "强调", "补充", "解释", "宣布", "低语",
                 "耳语", "喊道", "叫道", "抗议", "笑着说", "点头说", "摇头说",
                 "叹道", "骂道", "喝道"),
    meta_markers=("这句", "这两个字", "这个称呼", "所谓", "名为", "形容",
                  "说法", "写着", "称作", "叫做",
                  # 一环实测：第1卷有「（注：指非正统的宗教派别）」，是注释不是对话
                  "注：", "译注", "原注", "注)", "（注"),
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
    # 与二环共用一张动词表（一环验证过 12 个不够，会漏拦）
    agent_verbs=DIALOGUE_DOMAIN.agent_verbs,
    meta_markers=("所谓", "写道", "注明", "名为", "题为", "简称", "又称",
                  "注：", "译注", "原注", "（注"),
    onomatopoeia=DIALOGUE_DOMAIN.onomatopoeia,
    sentence_hints=DIALOGUE_DOMAIN.sentence_hints,
    negative_ok_evidence=("非对话", "无证据"),
    # V7：这两个标签必须真的引用到叙述动作。否则模型可以随便贴「旁白吞并」
    # 来免疫 V2（它被当作"支持是对话"），等于给任何台词一个免检通道。
    evidence_requires_verb=("显式引述", "旁白吞并"),
)


@dataclass
class Verdict:
    accept: bool
    reason: str = ""
    rule: str = ""


_MARK_MAP = str.maketrans({
    "《": "「", "》": "」",
    "『": "「", "』": "」",
    "“": "「", "”": "」",
    "［": "「", "］": "」",
    "[": "「", "]": "」",
    "【": "「", "】": "」",
})


def _normalize_marks(s: str) -> str:
    """把各种括号形态统一成「」，用于 V4 的形态归一比对。

    这不是放宽判据 —— 只是承认"同一段原文可能以不同括号形态被喂给模型"。
    """
    return (s or "").translate(_MARK_MAP)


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
               full_text: str, quote: str = "",
               rendered_text: str = "") -> Verdict:
        """校验一条判定。

        full_text     : 原始原文（V4 的最终依据）
        rendered_text : **模型实际看到的文本**。若 prompt 做过任何标记替换
                        （括号换形态、加编号、插分隔符），必须传它，否则 V4 会假阳性。
        """
        d = self.domain
        ev = (evidence_type or "").strip()
        sp = (span or "").strip()
        lab = (label or "").strip()

        # V5 证据类型合法性
        if ev not in d.evidence_types:
            return Verdict(False, f"证据类型不在枚举内：{ev!r}", "V5")

        # V4 证据真实性
        #
        # 关键约定（2027-01-01 sota 实测的假阳性来源）：
        # V4 的比对基必须与"**喂给模型的文本**"一致。
        # 只要 prompt 对原文做过任何标记替换（把「」换成《》以便高亮、加 <D12|???> 编号、
        # 插分隔符），模型回抄的 span 就会带上替换后的形态，而拿它比对原始 full_text
        # 必然找不到 —— 首轮 115 条 V4 全部是这种假阳性，不是模型编造。
        #
        # 因此：优先用 rendered_text（模型实际看到的），其次 full_text，
        # 最后再试一次"括号形态归一后"的比对（《》↔「」、[]↔「」）。
        if ev not in ("无直接证据", "无证据"):
            core = sp.replace("…", "").replace("...", "").strip()
            if len(core) >= 4:
                bases = [t for t in (rendered_text, full_text) if t]
                if not any(core in b for b in bases):
                    norm_core = _normalize_marks(core)
                    if not any(norm_core in _normalize_marks(b) for b in bases):
                        return Verdict(
                            False,
                            f"证据片段在原文中找不到：{core[:30]!r}"
                            f"（已试 rendered_text/full_text/形态归一）", "V4")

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

        # V7 某些证据类型必须真的引用到动作动词，否则是空贴标签
        #
        # 坑：单字动词（道/说/问/答/喊/叫/嚷）在中文里大量出现在非说话语境
        # （不知道 / 味道 / 问题 / 答案 / 叫做 / 喊价）。裸 in 检查会误判 ——
        # 实测「「我不知道耶。」」因为含「知道」而被当成"有动作动词"。
        # 因此：双字以上动词可直接匹配；单字动词必须靠「主体名+动词」约束。
        if ev in d.evidence_requires_verb:
            strong = any(len(v) >= 2 and v in sp for v in d.agent_verbs)
            if not strong and not self._name_plus_verb(sp):
                return Verdict(False,
                               f"标为「{ev}」但证据里没有可靠的动作动词"
                               f"（单字动词须带主体名）", "V7")

        return Verdict(True, "", "")


def parse_evidence_line(parts: list[str]
                        ) -> tuple[str, str, str, str] | None:
    """解析 `编号|判定|证据类型|证据片段`。返回 (编号, 判定, 类型, 片段)。"""
    if len(parts) < 4:
        return None
    return parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
