"""Apply the 2026-12-31 second-round adjudications (prompt-A/B driven)."""
import json
from pathlib import Path

OV = Path(__file__).resolve().parent / "overrides"

ADD = {
    4: {
        "101": {"label": "赫萝", "why": "L347 赫萝一副「早知道就不问了」的表情，神态字幕可挂住主体"},
        "103": {"label": "无人称引语", "why": "L350 明写艾凡以「小得可怜」来形容特列欧，属被谈论的说法"},
        "115": {"label": "无人称引语", "why": "L402 明写罗伦斯被人询问「有何贵事？」，属被引用的问句"},
        "122": {"label": "无人称引语", "why": "L415 明写罗伦斯还来不及询问「怎么了吗？」，属被谈论的问句"},
        "1351": {"label": "无人称引语", "why": "L3448 是罗伦斯重复一遍「除非有奇迹发生」，属被复述的话"},
        "1503": {"label": "面包店老板", "why": "L3866 是面包店老板对里恩都的劝告，L3867 里恩都反问"},
        "1524": {"label": "村民", "why": "L3899 村民被罗伦斯气势压倒沉默，L3900 是村民发问"},
        "295": {"label": "男子", "why": "L778 回答的男子吞吞吐吐，是上一句发言的延续"},
        "391": {"label": "艾凡", "why": "L1039 艾凡急忙补充说，L1040 是他补充的内容"},
        "281": {"label": "人们", "why": "L753 明写「大家异口同声」"},
    },
    5: {
        "97": {"label": "北方皮草商", "why": "L392 那名房客即后文自报姓名的可鲁卡•库斯（北方皮草商）"},
        "659": {"label": "芙洛儿", "why": "L1817 明写伊弗（芙洛儿）转头看向罗伦斯答道"},
        "1452": {"label": "无人称引语", "why": "L1452 明写罗伦斯不确定赫萝打不打算回答「大笨驴」，属未说出的假设"},
    },
    1: {
        "936": {"label": "梅迪欧商行的人", "why": "L1975 后方传来追兵的「找到了」"},
    },
    2: {
        "558": {"label": "检查官", "why": "L1457 传来检查官的叹息与「聪明的判断」"},
        "559": {"label": "检查官", "why": "L1459 明写检查官一边说一边写字"},
    },
}

for vol, items in ADD.items():
    path = OV / f"vol{vol}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(items)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vol{vol}: {len([k for k in data if k.isdigit()])} overrides")
