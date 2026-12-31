"""Append adjudications from the sample-audit sweeps to overrides/volN.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OV = HERE / "overrides"

ADD = {
    1: {
        "713": {"label": "罗伦斯",
                "why": "L1489 明写「杰廉『一定』有利可图」，引号是罗伦斯心里对杰廉的判断，主体是杰廉"},
    },
    2: {
        "131": {"label": "商行老板", "why": "L397-399 老板担心地走近赫萝，罗伦斯也走近，L400 是老板在问"},
        "234": {"label": "无人称引语", "why": "L690「呼噜——呼噜——」是鼾声拟声"},
        "242": {"label": "赫萝", "why": "L712 赫萝站起身注视前方，L713 是她开口，L714 罗伦斯反问"},
        "549": {"label": "检查官", "why": "L1440 被点名的是罗伦斯，L1439 是检查官在叫下一个"},
        "819": {"label": "商人", "why": "L2097 明写「所有人都会说出这样的话」，泛指各商行店主"},
        "1176": {"label": "罗伦斯", "why": "L3128 明写「罗伦斯捉弄着赫萝这么说道」"},
        "1401": {"label": "罗伦斯", "why": "L3956 明写「罗伦斯再次问道」"},
    },
    3: {
        "228": {"label": "罗伦斯", "why": "L645-647 是罗伦斯的内心，L648 是他开口问"},
    },
    5: {
        "57": {"label": "无人称引语", "why": "L236「外地商人证明牌」是罗伦斯拿到的木牌名称，属被谈论的词"},
        "171": {"label": "无人称引语", "why": "L572 开门时的沉默，未指向具体主体"},
        "474": {"label": "罗伦斯", "why": "L1298 明写「罗伦斯……还是回答了句『是啊』」"},
        "1132": {"label": "赫萝", "why": "L2981 赫萝一边用眼神道歉一边接续说"},
        "1142": {"label": "无人称引语", "why": "L3009 明写「都会加上『所以在这里分手吧』这句话」"},
        "1405": {"label": "无人称引语", "why": "L3818 明写「那眼神应该是『不准触碰抵押品』的意思」"},
        "1424": {"label": "无人称引语", "why": "L3861 罗伦斯没让赫萝说完「着？」，是被截断的字"},
    },
}

for vol, items in ADD.items():
    path = OV / f"vol{vol}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(items)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vol{vol}: {len([k for k in data if k.isdigit()])} overrides")
