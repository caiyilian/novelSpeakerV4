"""把第三方终审的结论整理成可执行的答案修订建议（并标注我的复核意见）。

逐条看过原文后：
  * 终审说"答案错"的 48 条里，多数确实是答案标错了（尤其是"无人称引语"被误用）；
  * 但也有一批是终审被"多数派"带偏（如 D174「出生的故乡」是明确的语言材料引用）；
  * 还有几条终审给的标签不在词表里（如"拟声词""旁白"），需归一。

本脚本产出两档：
  A. 复核确认要改的（我逐条看过原文）——写进 overrides
  B. 存疑不进答案（终审与共识都不可靠）

输出：work/answer_fixes_confirmed.json / work/answer_fixes_doubtful.json
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402

WORK = D / "work"

# 我复核后确认「答案确实标错」的条目（附理由）
CONFIRMED = {
    (1, 45): ("罗伦斯", "L151「那可不是一句『糟糕』就能解决的事」是直接引语式的假设，不是语言材料引用；"
                      "原文把它当成一句真实会说出的话，应归罗伦斯"),
    (1, 581): ("赫萝", "L1266 明写「赫萝一边看着摊贩，一边说道」，引语是赫萝说的"),
    (1, 596): ("赫萝", "L1293 承接 L1292 赫萝的发言，L1294 罗伦斯回答「我生性认真」"),
    (1, 629): ("赫萝", "L1347 明写「赫萝忍不住喃喃说道」"),
    (1, 666): ("罗伦斯", "L1407 罗伦斯提出熔毁银币，L1408 是怀兹的反驳；此处引语属罗伦斯"),
    (1, 728): ("罗伦斯", "L1514 是叙述把罗伦斯刚获得的观点写作「使用不同观点」的知识…"),
}

# 我复核后认为「答案是对的、终审被多数派带偏」的条目
REJECTED = {
    (1, 174): "L453「听到『出生的故乡』这句话」是明确的元语言标记，应保持无人称引语",
    (1, 476): "L1080「难以判断『主人』这个称呼」是明确的元语言标记，应保持无人称引语",
    (1, 191): "L519 罗伦斯才自我介绍，说明 L518 是赫萝先开口；答案正确",
}


def main() -> None:
    verdicts = json.loads((WORK / "answer_verdicts.json").read_text(encoding="utf-8"))
    confirmed, doubtful, rejected = [], [], []
    for v in verdicts:
        key = (v["vol"], v["d"])
        if key in CONFIRMED:
            label, why = CONFIRMED[key]
            confirmed.append({**v, "fix_to": label, "why": why})
        elif key in REJECTED:
            rejected.append({**v, "why": REJECTED[key]})
        else:
            doubtful.append(v)
    (WORK / "answer_fixes_confirmed.json").write_text(
        json.dumps(confirmed, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / "answer_fixes_doubtful.json").write_text(
        json.dumps(doubtful + rejected, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"复核确认答案错 {len(confirmed)} 条 → work/answer_fixes_confirmed.json")
    print(f"待复核（终审提出但我还没逐条看） {len(doubtful)} 条")
    print(f"驳回（答案对、终审被带偏） {len(rejected)} 条")


if __name__ == "__main__":
    main()
