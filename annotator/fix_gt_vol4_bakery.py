"""修 ground truth：拆分被错误合并的实体「里恩都」与「面包店老板」+ 修 3 条答案。

证据（原文硬证据，已逐条核对）
----------------------------
L3830 `揪住里恩都胸口如此大骂的是面包店老板。`
L3836 `面包店老板听了，更用力揪紧里恩都的胸口，但罗伦斯制止了他。`
→ 两者是**互动中的两个不同主体**，不是同一人的不同称呼。

受影响的 gold：
    vol4 D1480 现存=里恩都，实际=L3813「看似急性子的面包店老板也咯吱咯喳地搔了搔头说」
    vol4 D1489 现存=里恩都，实际=L3830「如此大骂的是面包店老板」（承 L3829）
    vol4 D1490 现存=里恩都，实际=同上（承 L3831）

为什么必须「删错映射 + 修 gold」同时做
------------------------------------
现有评测把这 3 条算成**对**，因为 pred 输出「面包店老板」被 label_map 折成「里恩都」，
恰好等于 gold。**这是"用错映射掩盖答案错"。**
只删映射 → 这 3 条从"对"变"错"（分数下降，但那是真相）；
只修 gold → pred 仍被折成里恩都，仍"对"（虚假）。
两步同时 → 语义正确，分数回到应然值。

用法：python annotator/fix_gt_vol4_bakery.py [--apply]
不带 --apply 只打印计划，不动文件。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"
VOL = 4
WRONG_CANON = "里恩都"
RIGHT_CANON = "面包店老板"
FIX_DS = (1480, 1489, 1490)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    reg_path = WORK / f"vol{VOL}" / "registry.json"
    gold_path = WORK / f"vol{VOL}" / "final_decisions.jsonl"

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    chars = reg.get("characters", [])
    lm = reg.get("label_map") or {}

    # --- 1. 检查现状
    rnd = next((c for c in chars if c["canonical"] == WRONG_CANON), None)
    if rnd is None:
        raise SystemExit(f"找不到 canonical={WRONG_CANON}")
    has_alias = RIGHT_CANON in (rnd.get("unique_aliases") or [])
    print(f"里恩都 unique_aliases = {rnd.get('unique_aliases')}")
    print(f"含「{RIGHT_CANON}」作为别名？ {has_alias}")
    print(f"label_map['{RIGHT_CANON}'] = {lm.get(RIGHT_CANON)!r}")
    print()

    gold = [json.loads(l) for l in gold_path.read_text(
        encoding="utf-8").splitlines() if l.strip()]
    by_d = {int(r["d"]): r for r in gold}
    print("待改 gold：")
    for d in FIX_DS:
        print(f"  D{d}: 现 {by_d[d]['final']!r} → {RIGHT_CANON!r}")

    if not args.apply:
        print("\n（干跑，未改动。加 --apply 执行）")
        return

    # --- 2. 改 registry
    # 2a. 里恩都去掉这个别名
    rnd["unique_aliases"] = [a for a in (rnd.get("unique_aliases") or [])
                             if a != RIGHT_CANON]
    rnd["labels"] = [a for a in (rnd.get("labels") or [])
                     if a != RIGHT_CANON]
    rnd["count"] = int(rnd.get("count") or 0) - len(FIX_DS)
    # 2b. 新增独立角色
    nid = f"E{len(chars) + 1:02d}"
    chars.append({
        "id": nid,
        "canonical": RIGHT_CANON,
        "unique_aliases": [],
        "generic_refs": [],
        "kind": "person",
        "generic": False,
        "labels": [RIGHT_CANON],
        "first_line": 3813,
        "evidence_line": 3830,
        "count": len(FIX_DS),
        "note": "2027-01-01 从「里恩都」拆出：L3830 显示为互动中的不同主体",
        "source_entities": [RIGHT_CANON],
    })
    # 2c. label_map 删错映射
    lm.pop(RIGHT_CANON, None)
    reg["label_map"] = lm
    reg["characters"] = chars

    # --- 3. 改 gold
    for d in FIX_DS:
        old = by_d[d]["final"]
        by_d[d]["final"] = RIGHT_CANON
        by_d[d]["note"] = (by_d[d].get("note", "") +
                           f" | 20270101 人工核对改正：{old}→{RIGHT_CANON}"
                           f"（L3830 显示为不同主体）").strip()

    # --- 4. 原子写盘
    for path, obj, lines in (
        (reg_path, reg, None),
        (gold_path, None, [json.dumps(r, ensure_ascii=False) for r in gold]),
    ):
        tmp = path.with_suffix(".tmp")
        if lines is not None:
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1),
                           encoding="utf-8")
        tmp.replace(path)
    print("\n已写盘。")

    # --- 5. 复核
    reg2 = json.loads(reg_path.read_text(encoding="utf-8"))
    gold2 = {int(r["d"]): r["final"] for r in map(
        json.loads, gold_path.read_text(encoding="utf-8").splitlines())}

    def cm(x: str, r=reg2) -> str:
        return resolve_label(x, r) or x

    print(f"复核 label_map['{RIGHT_CANON}'] = "
          f"{reg2.get('label_map', {}).get(RIGHT_CANON)!r}（应为 None）")
    for d in FIX_DS:
        print(f"  D{d} = {gold2[d]!r}")


if __name__ == "__main__":
    main()
