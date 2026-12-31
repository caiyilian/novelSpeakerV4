"""子代理复核结论汇总（我逐条核对后的最终裁定）。

三个子代理（vol1 / vol2+3 / vol4 / vol5）各自独立读了批次，给出"答案是否标错"。
我在收到汇报后**逐条回原文核对**，下面是最终裁定表：

  CONFIRM  子代理说错、我核对后同意 → 改答案
  REJECT   子代理说错、我核对后不同意 → 保持答案（附理由）
  PENDING  我还没逐条看的
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
OV = ROOT / "tools" / "truth_cleanup" / "overrides"

# 我核对后同意的答案修订
CONFIRM = {
    (4, 737): ("罗伦斯", "L1845「把她无法顺利把罗伦斯说的一番话串联起来」——L1843 是罗伦斯在说明教会说法"),
    (4, 883): ("无人称引语", "L2225「『钱』这东西用了就没了」是叙述议论，无说话主体"),
    (4, 971): ("塞姆", "L2435「罗伦斯的视线对上了塞姆犀利的目光」——话是塞姆回应的"),
    (4, 1089): ("罗伦斯", "L2710「就是没收我的财产」指罗伦斯自己，L2707 同属他"),
    (2, 681): ("卸货工", "L1740「商行的卸货工也从里面走了出来」，L1743「中年卸货工刚开始说话」"),
    (3, 640): ("赫萝", "L1703「收下信件的赫萝瞇起眼睛瞪着罗伦斯」，L1705「赫萝听了」"),
    (3, 492): ("商人", "L1297「约有三名商人」、L1298「三人…大喊」，原文无「三名商人」这一实体"),
    (5, 319): ("罗伦斯", "L919-920 罗伦斯耸肩后说「一开始就该提出来」，L921 是赫萝认同"),
    (5, 358): ("罗伦斯", "L1052「罗伦斯早上向阿洛德询问…」承接 L1051 的提问"),
    (5, 472): ("罗伦斯", "L1294-1295 罗伦斯接话，L1297 赫萝才举例"),
    (5, 540): ("无人称引语", "L1507「修女连敲门时发出的『叩、叩』声响」是拟声"),
    (5, 663): ("伊弗", "L1822「伊弗的声音听来胆量十足」，L1828「你说的避免亏大钱」是她引述自己的话"),
    (5, 704): ("伊弗", "L1915 伊弗发言的延续，L1921 她「我再强调一遍」"),
    (5, 1079): ("罗伦斯", "L2860 罗伦斯开小孩夜间小便的玩笑，L2862 是他叮嘱"),
    (5, 1091): ("赫萝", "L2884 赫萝说「凡事多练习」，L2886 紧接着问要不要练习"),
    (5, 1244): ("梅尔妲", "L3316「梅尔妲一边把淡茶色饮料倒进木杯中，一边答道」，L3317 是她的延续"),
}

# 子代理提出但我核对后不同意的
REJECT = {
    (4, 1383): "L3527 明写「艾凡的责难」，指 L3524-3526 的连续指责；答案「艾凡」正确",
    (3, 489): "原文 L1278「站在门外的是马克店里的小伙子」，答案已是该实体，只差命名粒度，不是错人",
    (2, 641): "L1647「罗伦斯还来不及说『咦？』」，答案「罗伦斯」在「来不及说」这一口径下可辩，不翻判",
}


def main() -> None:
    by_vol: dict[int, dict] = {}
    for (vol, d), (label, why) in CONFIRM.items():
        by_vol.setdefault(vol, {})[str(d)] = {"label": label, "why": f"[子代理复核] {why}"}
    for vol, items in by_vol.items():
        path = OV / f"vol{vol}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(items)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"vol{vol}: +{len(items)} 条（共 {len([k for k in data if k.isdigit()])} 条裁定）")
    print(f"\n确认改答案 {len(CONFIRM)} 条；驳回 {len(REJECT)} 条")
    (ROOT / "work" / "subagent_review_final.json").write_text(
        json.dumps({"confirmed": [{"vol": v, "d": d, "label": l, "why": w}
                                  for (v, d), (l, w) in CONFIRM.items()],
                    "rejected": [{"vol": v, "d": d, "why": w}
                                 for (v, d), w in REJECT.items()]},
                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
