"""Prompt templates (versioned). General rules only — never book-specific examples."""
from __future__ import annotations

import json

PROMPT_VERSION = "p1.0"

ENTITY_SYSTEM = """你是小说文本的结构分析员，负责建立人物实体表。你只输出 JSON，不解释。"""

ENTITY_RULES = """任务：从这一整卷小说原文中，找出所有可能说话、或被当作说话人指代的实体，为每个实体确定唯一的规范称呼。

规则（必须全部遵守）：
1. 规范称呼优先使用本名。若本名是多段式译名（含分隔号，或含贵族介词），
   只在本名各段中选“在正文里作为独立称呼出现次数最多”的一段；
   贵族介词、领地、家族名这三类段不得选作规范称呼。
2. 化名、艺名、绰号、称号不得作为规范称呼；只有本卷完全没有本名时才例外。
3. unique_aliases 只收能唯一指向该实体的写法：全名、明确的化名、称号加名。
4. generic_refs 收职业、性别、年龄、亲属关系等泛称。泛称不能唯一指代，
   绝不能放进 unique_aliases，否则会把不同的人并成一个。
5. 多人一起发言的群体单列，kind 填 group。
6. 同一卷内 canonical 不得重复；若两个实体确实同名，用最小限定词区分。
7. first_line 是该实体第一次出现的行号；evidence_line 是能证明其称呼或身份的行号。
8. 拿不准的实体也要列，note 写“存疑”，不要凭空编造不存在的名字。
9. 只输出 JSON，不要输出任何解释、前言、后记。"""

ENTITY_SCHEMA = """输出格式：
{"characters":[{"id":"C01","canonical":"","unique_aliases":[],"generic_refs":[],
"kind":"person","first_line":1,"evidence_line":1,"note":""}]}"""


def entity_messages(novel_text: str, label_vocab: dict[str, int]) -> list[dict]:
    vocab = "、".join(f"{k}({v})" for k, v in label_vocab.items())
    user = (
        ENTITY_RULES
        + "\n\n【参考】现有标注里出现过的称呼（可能有错，只用于查漏，不要照抄）：\n"
        + vocab
        + "\n\n【原文】每行以 L行号 开头：\n"
        + novel_text
        + "\n\n"
        + ENTITY_SCHEMA
    )
    return [{"role": "system", "content": ENTITY_SYSTEM}, {"role": "user", "content": user}]


BLIND_SYSTEM = """你是小说对话的说话人标注员。你只依据原文证据判断，只输出规定格式的行。"""

BLIND_RULES = """读下面的场景原文，判断每一句带 [D编号] 的引语是谁说的。

要求：
1. 只依据原文证据判断。不要因为“可用称呼”里出现了某个名字，就猜测未揭晓身份的人是他。
2. 身份在文中尚未揭晓时，用当时可指代的职业或身份来标，不要用还没出现的名字。
3. 标签优先使用“可用称呼”里的规范称呼；没有对应实体时用职业或身份。
4. 以下情况标“无人称引语”：纯环境声、动物声、物体声；被当作语言材料谈论的词句；
   没有任何具体人物能挂住的引用。若上下文有某人的动作、神态、心理或言说能挂住这句引语，
   就归该人物，不要标无人称引语。
5. 短语气词、应答词、省略号仍然是发言；内心独白归该人物。
6. 每句必须给一个证据行号，且该行必须在本场景内。给不出就写 UNKNOWN。
7. 每句一行，格式：D编号|标签|L行号|不超过20字的依据
8. 不要输出表头、解释、空行或任何其他内容。"""


def _entity_block(entities: dict) -> str:
    rows = []
    for c in entities.get("characters", []):
        rows.append(
            f"- {c['canonical']}"
            + (f"（别名：{'、'.join(c.get('unique_aliases', []))}）" if c.get("unique_aliases") else "")
            + (f"［泛称：{'、'.join(c.get('generic_refs', []))}］" if c.get("generic_refs") else "")
        )
    return "\n".join(rows)


def blind_messages(scene_text: str, d_ids: list[int], entities: dict) -> list[dict]:
    user = (
        f"【可用称呼】\n{_entity_block(entities)}\n\n"
        f"【本场景引语】D{d_ids[0]}–D{d_ids[-1]}，共 {len(d_ids)} 句。\n\n"
        f"【场景原文】\n{scene_text}\n\n{BLIND_RULES}"
    )
    return [{"role": "system", "content": BLIND_SYSTEM}, {"role": "user", "content": user}]


AUDIT_SYSTEM = """你是严格的校对员。你的任务是找出“说话人判断错误”，不是挑写法。只输出规定格式的行。"""

AUDIT_RULES = """下面给出场景原文与现有标注。现有标注可能有错，也可能只是写法不同。

要求：
1. 只找“说话人判断错误”的条目。
2. 若现有标注与你的判断指向同一个人物，只是称呼写法不同，视为正确，不要报。
3. 没有把握的不要报；不要为了凑数而报。
4. 每条一行：D编号|建议标签|L行号|不超过25字的理由
5. 没有错误就只输出 OK，不要输出其他内容。"""


def audit_messages(scene_text: str, pairs: list[tuple[int, str]]) -> list[dict]:
    current = "\n".join(f"D{d}={lab}" for d, lab in pairs)
    user = (
        f"【现有标注】\n{current}\n\n【场景原文】\n{scene_text}\n\n{AUDIT_RULES}"
    )
    return [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": user}]


REVERSE_SYSTEM = """你是小说场景分析员。你按人物整理台词，只输出规定格式的行。"""

REVERSE_RULES = """读下面的场景原文，按人物列出本场景中每个人物说了哪几句。

要求：
1. 只列有原文证据支持的台词；没说话的人物不要列。
2. 每句引语只能归一个人物；若确实有两种合理解读，在标签后加 ? 并把两个人物都列出。
3. 不要遗漏任何一句带 [D编号] 的引语。
4. 每个人物一行：人物|D12,D15,D18
5. 不要输出表头、解释或空行。"""


def reverse_messages(scene_text: str, d_ids: list[int], entities: dict) -> list[dict]:
    user = (
        f"【可用称呼】\n{_entity_block(entities)}\n\n"
        f"【本场景引语】D{d_ids[0]}–D{d_ids[-1]}\n\n"
        f"【场景原文】\n{scene_text}\n\n{REVERSE_RULES}"
    )
    return [{"role": "system", "content": REVERSE_SYSTEM}, {"role": "user", "content": user}]


ARBITER_SYSTEM = """你是资深小说编辑，负责最终裁定一句引语的说话人。你只输出一行结果。"""
ARBITER_RULES = """下面是一条引语的上下文，以及若干候选标签（来自不同标注者的独立判断）。

要求：
1. 依据原文判断，只能选一个标签。
2. 必须给证据行号，且该行必须真的支持你的判断。
3. 若两个候选都有直接文本证据、确实无法区分，输出 AMBIGUOUS。
4. 可以维持候选中的任意一个，不要为了改而改。
5. 只输出一行：D编号|最终标签|L行号|置信度1-5|不超过30字的理由"""


def arbiter_messages(
    d_id: int,
    context_text: str,
    candidates: list[tuple[str, str]],
    entities: dict,
) -> list[dict]:
    cand = "\n".join(f"- {lab}：{why}" for lab, why in candidates)
    user = (
        f"【候选】\n{cand}\n\n【可用称呼】\n{_entity_block(entities)}\n\n"
        f"【上下文】\n{context_text}\n\n【目标】D{d_id}\n\n{ARBITER_RULES}"
    )
    return [{"role": "system", "content": ARBITER_SYSTEM}, {"role": "user", "content": user}]


LABEL_GROUP_SYSTEM = """你是小说实体归并员。你只输出 JSON，不解释。"""

LABEL_GROUP_RULES = """下面是同一卷小说里出现过的全部说话人标签，每个标签附出现次数与最多三条上下文样例。

任务：把这些标签归并为实体组，并为每组确定唯一的规范称呼。

规则：
1. 同一人物的不同写法必须合并；不同人物绝不能合并。
2. 规范称呼优先用本名。本名是多段式译名（含分隔号或贵族介词）时，
   只在本名各段中选“在正文里作为独立称呼出现次数最多”的一段；
   贵族介词、领地、家族名段不得选作规范称呼。
3. 化名、艺名、绰号、称号不得作为规范称呼；本卷没有本名时才例外。
4. 只以职业或身份称呼、又无法确认是同一个人的，不要合并。
5. 泛称若只对应一个未具名角色，可以保留为该组规范称呼；
   若可能对应多个不同角色，单独成组，并在 note 写“泛称，可能多指”。
6. 每个输入标签必须且只能出现在一个组里，不得遗漏、不得重复。
7. 只输出 JSON，不要输出任何解释。

输出格式：
{"groups":[{"canonical":"","labels":[],"kind":"person","note":""}]}"""


def label_group_messages(block: str, labels: list[str], preferred: list[str] | None = None) -> list[dict]:
    user = (
        LABEL_GROUP_RULES
        + ("\n\n【跨卷沿用】以下规范称呼已在前卷确定；若本卷确有同一人物，必须沿用，不得另起名字：\n"
           + "、".join(preferred) if preferred else "")
        + "\n\n【必须覆盖的标签】\n" + "、".join(labels)
        + "\n\n【标签与样例】\n" + block
    )
    return [{"role": "system", "content": LABEL_GROUP_SYSTEM}, {"role": "user", "content": user}]
