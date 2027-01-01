"""交叉分析：差异集 ∩ E1 结构分类，看结构类别能否帮差异集仲裁。

差异集 365 条里 60.8% 是 A 自己的错。若能用一个便宜的信号区分
"起点对A错" vs "起点错A对"，就能在差异集上做有效仲裁。
候选信号：E1 给的结构类别（vol4 有全量分类）。
"""
import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label

W = ROOT / "work"
O = W / "inline"
NON = "无人称引语"
vol = 4
gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
cm = lambda x: resolve_label(x, reg) or x
start = {}
for line in (ROOT / "annotator/results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(encoding="utf-8").splitlines():
    if "|" in line:
        a, b = line.split("|", 1)
        start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()

pa = {int(k): v for k, v in json.loads((O / f"vol{vol}_pureabc_A.json").read_text(encoding="utf-8")).items()}
cats = {int(k): v for k, v in json.loads((O / f"vol{vol}_e1v2_cats.json").read_text(encoding="utf-8")).items()}

diff = [d for d in gold if d in pa and pa.get(d) and cm(pa[d]) != cm(start.get(d, ""))]
print(f"vol4 差异集 {len(diff)} 条")

# 差异集按 E1 类别分组
print(f"\n{'类别':<6}{'差异条数':>8}{'其中起点错':>10}{'其中A对':>8}{'精确率':>8}")
for c in "ABCDE":
    ids = [d for d in diff if cats.get(d, {}).get("cat") == c]
    if not ids:
        continue
    e = sum(1 for d in ids if cm(start.get(d, "")) != cm(gold[d]))
    a_ok = sum(1 for d in ids if cm(pa[d]) == cm(gold[d]))
    print(f"{c:<6}{len(ids):>8}{e:>10}{a_ok:>8}{100*e/len(ids):>7.1f}%")

# 关键信号：起点标签是"无人称"还是人名，与 A 的判断方向
print(f"\n=== 按「起点标签类型 × A 的判断方向」分组 ===")
print(f"{'方向':<22}{'条数':>6}{'起点错':>8}{'A对':>6}{'若采纳A净效果':>12}")
groups = collections.defaultdict(list)
for d in diff:
    o, a_ = cm(start.get(d, "")), cm(pa[d])
    dirn = ("起点=无人称→A给人" if o == NON else
            ("起点=人名→A给无人称" if a_ == NON else "人名A→人名B"))
    groups[dirn].append(d)
for k, ids in sorted(groups.items()):
    e = sum(1 for d in ids if cm(start.get(d, "")) != cm(gold[d]))
    a_ok = sum(1 for d in ids if cm(pa[d]) == cm(gold[d]))
    both_bad = len(ids) - e - a_ok if False else len(ids) - a_ok - (e - a_ok if False else 0)
    # 净效果 = A对 & 起点错 的条数，减去 A错 & 起点对 的条数
    Y = sum(1 for d in ids if cm(start.get(d, "")) == cm(gold[d]) and cm(pa[d]) != cm(gold[d]))
    print(f"{k:<22}{len(ids):>6}{e:>8}{a_ok:>6}{a_ok-Y:>12}")

# 最强的免费信号：起点 = 无人称 且 A 给人名 → 这是不是好信号？
print(f"\n=== 局部信号检验 ===")
for cond, nm in (
    (lambda d: cm(start.get(d, "")) == NON and cm(pa[d]) != NON, "起点无人称→A给人"),
    (lambda d: cm(start.get(d, "")) != NON and cm(pa[d]) == NON, "起点人名→A给无人称"),
):
    ids = [d for d in diff if cond(d)]
    a_ok = sum(1 for d in ids if cm(pa[d]) == cm(gold[d]))
    brk = sum(1 for d in ids if cm(start.get(d, "")) == cm(gold[d]))
    print(f"  {nm}: {len(ids)} 条，采纳A修正 {a_ok}、破坏 {brk}，净 {a_ok-brk:+d}")
