"""Second adjudication round from the re-run of the changed-layer audit."""
from __future__ import annotations

import json
from pathlib import Path

OV = Path(__file__).resolve().parent / "overrides"

FIX = {
    5: {
        "110": ("无人称引语", "L416 明写「溶解了『妖艳』两字」，属被谈论的词"),
        "1359": ("无人称引语", "L3655 是叙述引述「仅限以现金采买雷诺斯皮草」这个提案"),
        "1360": ("无人称引语", "L3656 明写「名为『捐赠金』」，属被谈论的名词"),
    },
    4: {
        "894": ("男子", "L2254 村民们站起身，L2257 是其中一名男子对艾莉莎的呵斥；伊玛在 L2259 才上前"),
    },
}

for vol, items in FIX.items():
    path = OV / f"vol{vol}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for d, (label, why) in items.items():
        data[d] = {"label": label, "why": why}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vol{vol}: {len([k for k in data if k.isdigit()])} overrides")
