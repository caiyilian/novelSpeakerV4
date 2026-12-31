"""把复核确认的答案错误写进 overrides，重建答案并重算。

两组：
  CONFIRMED  我逐条看过原文、确认答案标错的条目
  KEEP       第三方终审说"答案错"但我复核后认为答案正确的条目（不再改）

第三组（还没逐条看的）保持不动，只在报告里列出。
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
OV = ROOT / "tools" / "truth_cleanup" / "overrides"
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"

# (vol, d) -> 应改成的标签 + 理由
CONFIRMED = {
    (1, 45): ("罗伦斯", "L151「那可不是一句『糟糕』就能解决的事」是把「糟糕」当成真会说的话来假设，不是语言材料引用"),
    (1, 581): ("赫萝", "L1266 明写「赫萝一边看着摊贩，一边说道」"),
    (1, 596): ("赫萝", "L1293 承接 L1292 赫萝发言，L1294 罗伦斯回答"),
    (1, 629): ("赫萝", "L1347 明写「赫萝忍不住喃喃说道」"),
    (1, 666): ("罗伦斯", "L1407 罗伦斯提出熔毁银币，L1408 是引语所属的提议者"),
    (1, 728): ("罗伦斯", "L1514 是罗伦斯刚获得的观点，引号是叙述给他的思考命名"),
    (1, 1129): ("赫萝", "L2416-2419 连续都是赫萝在讲村里的规矩"),
    (1, 1167): ("罗伦斯", "L2518 明写「罗伦斯在赫萝说话之前」已跑开，说明 L2517 是罗伦斯说的"),
    (2, 669): ("赫萝", "L1722 赫萝咀嚼面包聆听，L1721 是她对 L1720 的回答"),
    (3, 840): ("罗伦斯", "L2414 罗伦斯耸肩回应马克，L2417 是他继续分析"),
    (3, 993): ("罗伦斯", "L2797 明写「就在罗伦斯想着『这时间用餐的情况还真少见』时」"),
    (4, 617): ("罗伦斯", "L1568 是罗伦斯对艾莉莎「我先」的回应，L1569 艾莉莎点头后才下去"),
    (4, 669): ("罗伦斯", "L1703 明写「罗伦斯在艾莉莎被自己的话语赶进死胡同之前，打断她的话说道」"),
    (4, 703): ("罗伦斯", "L1767 是罗伦斯心里的猜测，不是台词"),
}

# 第三方判"答案错"，但我复核后认为答案正确
KEEP = {
    (1, 174): "L453「听到『出生的故乡』这句话」是元语言标记，应保持无人称引语",
    (1, 476): "L1080「难以判断『主人』这个称呼」是元语言标记",
    (1, 191): "L519 罗伦斯才自我介绍，说明 L518 是赫萝先开口",
    (3, 863): "L2465「叩」一声翻倒，是拟声词，答案的无人称引语正确",
    (4, 500): "L1274 是叙述给赫萝神态配的字幕式引号，答案的无人称引语正确",
    (5, 932): "L2503「啪哒」一声阖上书，是拟声，答案正确",
}


def main() -> None:
    by_vol: dict[int, dict] = {}
    for (vol, d), (label, why) in CONFIRMED.items():
        by_vol.setdefault(vol, {})[str(d)] = {"label": label, "why": f"[答案复核] {why}"}
    for vol, items in by_vol.items():
        path = OV / f"vol{vol}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(items)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"vol{vol}: +{len(items)} 条答案修订 (共 {len([k for k in data if k.isdigit()])} 条裁定)")
    print(f"\n确认改答案 {len(CONFIRMED)} 条；驳回终审 {len(KEEP)} 条")


if __name__ == "__main__":
    main()
