"""Third adjudication round (unchanged-layer sample audit, all volumes)."""
from __future__ import annotations

import json
from pathlib import Path

OV = Path(__file__).resolve().parent / "overrides"
FIX = {
    1: {
        "191": {"label": "赫萝", "why": "L518 的迟疑因她不知对方名字，L519 罗伦斯才自我介绍"},
        "540": {"label": "杰廉", "why": "L1197-1199 杰廉登场并举杯，L1200 是他问皮草卖得如何"},
        "541": {"label": "罗伦斯", "why": "L1203 明写罗伦斯先喝酒才回答，L1204「秘密」即其答复"},
        "1006": {"label": "罗伦斯", "why": "L2131 马贺特回应「一点也没错」，故 L2130 是罗伦斯的分析"},
    },
    3: {
        "1178": {"label": "无人称引语", "why": "L3585 是叙述写赫萝下「口」颇重地咬，引号内是字眼不是发言"},
    },
    5: {
        "279": {"label": "无人称引语", "why": "L794 明写女孩「连说一句『这不能说』都没说」，是未出口的话"},
        "611": {"label": "芙洛儿", "why": "L1686 明写「听到伊弗帮忙补充说道」，伊弗即芙洛儿"},
        "1345": {"label": "芙洛儿", "why": "L3607 明写「伊弗的声音却依然冷静」，L3608-3609 是她在说话"},
        "1351": {"label": "罗伦斯", "why": "L3623 明写「如果罗伦斯没有缩回手臂」，说明是罗伦斯在说话"},
        "1370": {"label": "无人称引语", "why": "L3695-3697 是两人同时沉默的省略号，无单一主体"},
        "1371": {"label": "无人称引语", "why": "同上，L3698「两人沉默不语地互瞪着」"},
    },
}

for vol, items in FIX.items():
    path = OV / f"vol{vol}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for d, val in items.items():
        data[d] = val
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vol{vol}: {len([k for k in data if k.isdigit()])} overrides")
