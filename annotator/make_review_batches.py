"""把"所有方法都判错、且答案可能有问题"的条目整理成子代理可分派的批次。

输出：work/review_batches/volN_batchK.md —— 每份含 8–12 条，带完整上下文，
供子代理独立判断"答案是否标错"，并给出有理有据的理由。

不入批的原则：
  * 已在 overrides 里人工裁定过的（答案已被我确认过）
  * 已经在本轮确认修正的 14 条
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label  # noqa: E402
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"
OV = ROOT / "tools" / "truth_cleanup" / "overrides"

# 已确认修正的（见 apply_answer_fixes.py）
ALREADY_FIXED = {
    (1, 45), (1, 581), (1, 596), (1, 629), (1, 666), (1, 728), (1, 1129), (1, 1167),
    (2, 669), (3, 840), (3, 993), (4, 617), (4, 669), (4, 703),
}
# 已复核驳回的
ALREADY_REJECTED = {
    (1, 174), (1, 476), (1, 191), (3, 863), (4, 500), (5, 932),
}


def main() -> None:
    verdicts = json.loads((WORK / "answer_verdicts.json").read_text(encoding="utf-8"))
    suspects = {r["d"]: r for r in json.loads(
        (WORK / "answer_suspects.json").read_text(encoding="utf-8"))}
    todo = [v for v in verdicts
            if (v["vol"], v["d"]) not in ALREADY_FIXED
            and (v["vol"], v["d"]) not in ALREADY_REJECTED]
    print(f"待复核 {len(todo)} 条")

    out_dir = WORK / "review_batches"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_vol: dict[int, list] = {}
    for v in todo:
        by_vol.setdefault(v["vol"], []).append(v)

    cache = {}
    made = []
    for vol, items in sorted(by_vol.items()):
        if vol not in cache:
            lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
            recs = {r["d"]: r for r in build_records(vol)}
            reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
            cache[vol] = (lines, recs, reg)
        lines, recs, reg = cache[vol]
        per = 10
        for k in range(0, len(items), per):
            chunk = items[k:k + per]
            parts = [
                f"# 第 {vol} 卷 · 答案复核 第 {k//per + 1} 批（{len(chunk)} 条）",
                "",
                "下面是小说原文片段、当前的**参考答案**，以及一批独立标注者给出的**不同结论**。",
                "请逐条判断：**参考答案是否标错？**",
                "",
                "要求：",
                "1. 只依据原文判断，不要因为「很多人这么说」就同意。",
                "2. 每条给出结论与理由，理由必须引用原文行号。",
                "3. 特别注意这三类常见误判：",
                "   - 引号内容被当作**语言材料**谈论（原文出现「这句话」「这个称呼」「所谓」「名为」等）",
                "     → 应该是 `无人称引语`，即使附近有人名；",
                "   - 纯拟声（「咚」「啪唰」）→ `无人称引语`；",
                "   - 叙述给神态配的字幕式引号（「一副『X』的表情」）→ 主体明确时归主体。",
                "4. 输出格式（每条一行，不要解释段落）：",
                "   `D编号|答案对|` 或 `D编号|答案错|正确标签|L行号|理由（≤40字）` 或 `D编号|存疑|`",
                "",
            ]
            for v in chunk:
                d = v["d"]
                r = recs[d]
                ln = r["line"]
                parts.append(f"\n## D{d}（第 {ln} 行）\n")
                parts.append(f"- 引语：{r['quote']}")
                parts.append(f"- 参考答案：`{v['answer']}`")
                parts.append(f"- 独立标注者结论：`{v['consensus']}`"
                             f"（{v['n']}/{v['total']} 人这么认为）")
                parts.append("")
                for kk in range(max(1, ln - 12), min(len(lines), ln + 12) + 1):
                    mark = "**>>**" if kk == ln else ""
                    parts.append(f"    {mark} L{kk}: {lines[kk-1]}")
            path = out_dir / f"vol{vol}_batch{k//per + 1}.md"
            path.write_text("\n".join(parts) + "\n", encoding="utf-8")
            made.append((vol, k // per + 1, len(chunk), str(path)))
    for vol, k, n, p in made:
        print(f"  vol{vol} batch{k}: {n} 条 → {pathlib.Path(p).name}")


if __name__ == "__main__":
    main()
