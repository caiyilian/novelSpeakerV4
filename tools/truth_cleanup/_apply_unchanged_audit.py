"""Second round of unchanged-layer adjudications (round-1 sample audit)."""
from __future__ import annotations

import json
from pathlib import Path

OV = Path(__file__).resolve().parent / "overrides"
FIX = {
    4: {
        # 上一条引语是艾莉莎说的，这句承接且含「可是呐」（赫萝口癖）→ v2 正确
        "470": {"label": "赫萝", "why": "L1205 用「可是呐」「咱」口癖，是赫萝接续分析；L1206 罗伦斯才点头"},
        # 说话人是艾莉莎（她叹气），v2 正确
        "758": {"label": "艾莉莎", "why": "L1884 看见罗伦斯笑，艾莉莎疲惫地叹气，话是她说的"},
        # 罗伦斯是提问者（L1909 明写「身为说话者的罗伦斯」），v2 正确
        "773": {"label": "罗伦斯", "why": "L1909 明写「身为说话者的罗伦斯」，L1910 是他的提问"},
        # 伊玛在喊艾莉莎，v2 正确
        "1012": {"label": "伊玛", "why": "L2549 艾凡被伊玛推开，喊「艾莉莎」的是伊玛"},
    },
    2: {
        "913": {"label": "无人称引语", "why": "L2414 是叙述用「既单纯又明快」形容方法，属被使用的形容语"},
        "1401": {"label": "罗伦斯", "why": "L3956 明写「罗伦斯再次问道」"},
    },
}

for vol, items in FIX.items():
    path = OV / f"vol{vol}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for d, val in items.items():
        data[d] = val
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vol{vol}: {len([k for k in data if k.isdigit()])} overrides")
