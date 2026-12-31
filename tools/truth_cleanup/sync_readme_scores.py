"""Sync the README scheme table with work/rescore/scores.json."""
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
scores = json.loads((ROOT / "work/rescore/scores.json").read_text(encoding="utf-8"))["scores"]
by_name = {r["scheme"]: r for r in scores}

ORDER = [
    ("综合两层仲裁", "final_arbiter.py", 1),
    ("三通道仲裁", "arbiter3_agent.py", 2),
    ("分歧仲裁", "arbiter_agent.py", 3),
    ("精确契约", "arbiter5_agent.py", 4),
    ("对抗裁决", "refuter_agent.py", 5),
    ("场景块", "scene_block_agent.py", 6),
    ("判据修正", "np_refine_agent.py", 7),
    ("整卷通道", "evidence_annotate.py", 8),
    ("cont基线", "cont_agent.py", None),
]
NOTES = {
    "综合两层仲裁": "当前最优", "三通道仲裁": "与最优差 0.15pp", "分歧仲裁": "机制最简洁",
    "精确契约": "健壮性改进", "对抗裁决": "与分歧仲裁互补", "场景块": "场景级视野",
    "判据修正": "事后补救", "整卷通道": "第二信号源", "cont基线": "逐条滚动",
}

lines = ["| 排名 | 方案 | 脚本 | 归一后（主） | 严格 | 结论 |",
         "| ---: | --- | --- | ---: | ---: | --- |"]
for name, script, rank in ORDER:
    r = by_name[name]
    rank_txt = str(rank) if rank else "—"
    bold = "**" if rank == 1 else ""
    lines.append(
        f"| {rank_txt} | {bold}{name}{bold} | `{script}` | {bold}{r['avg_normalized']:.2f}%{bold} "
        f"| {r['avg_strict']:.2f}% | {NOTES[name]} |"
    )
table = "\n".join(lines)

readme = ROOT / "README.md"
s = io.open(readme, encoding="utf-8").read()
start = s.index("| 排名 | 方案 | 脚本 |")
end = s.index("\n\n", start)
s = s[:start] + table + s[end:]
io.open(readme, "w", encoding="utf-8").write(s)
print(table)
