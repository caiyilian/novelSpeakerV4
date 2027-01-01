"""核心分析：A 的结构分类与"当前标注是否正确"是否相关？

如果相关，分类可以当置信信号用（不直接改，只标记"这里可疑"）。
如果完全不相关，说明结构分类这条路没有信息价值。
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

for tag in ["e1v2"]:
    cats = {int(k): v for k, v in json.loads((O / f"vol{vol}_{tag}_cats.json").read_text(encoding="utf-8")).items()}
    errs = {d for d, g in gold.items() if cm(start.get(d, "")) != cm(g)}
    print(f"=== {tag}：{len(cats)} 条分类，起点真错 {len(errs)} 条 ===")
    print(f"\n{'类别':<6}{'条数':>6}{'起点已错':>8}{'其中who对':>10}{'who与起点同':>12}{'真错率':>8}")
    for c in "ABCDE":
        ids = [d for d, v in cats.items() if v["cat"] == c]
        if not ids:
            continue
        n_bad = sum(1 for d in ids if d in errs)
        has_who = [d for d in ids if cats[d]["who"] not in ("-", "")]
        who_ok = sum(1 for d in has_who if cm(cats[d]["who"]) == cm(gold[d]))
        who_same = sum(1 for d in has_who if cm(cats[d]["who"]) == cm(start.get(d, "")))
        print(f"{c:<6}{len(ids):>6}{n_bad:>8}{who_ok:>10}{who_same:>12}{100*n_bad/len(ids):>7.1f}%")

    # 最关键的判别力检验：who != 当前标注 的条目，真错率是否显著更高？
    print("\n=== 判别力检验（A 给的 who vs 当前标注）===")
    same = [d for d, v in cats.items() if v["who"] not in ("-", "") and cm(v["who"]) == cm(start.get(d, ""))]
    diff = [d for d, v in cats.items() if v["who"] not in ("-", "") and cm(v["who"]) != cm(start.get(d, ""))]
    for nm, ids in (("who == 当前标注", same), ("who != 当前标注", diff)):
        if not ids:
            continue
        n_bad = sum(1 for d in ids if d in errs)
        n_who_right = sum(1 for d in ids if cm(cats[d]["who"]) == cm(gold[d]))
        print(f"  {nm:<20} {len(ids):>5} 条 | 起点已错 {n_bad:>3} ({100*n_bad/len(ids):>5.1f}%) "
              f"| A的who正确 {n_who_right:>3} ({100*n_who_right/len(ids):>5.1f}%)")

    # 若把 "who != 当前标注" 的条目的 who 采纳，效果如何？
    print("\n=== 若只采纳「who != 当前标注」的条目 ===")
    out = dict(start)
    for d in diff:
        out[d] = cats[d]["who"]
    s0 = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
    s1 = sum(1 for d, g in gold.items() if cm(out.get(d, "")) == cm(g))
    hit = sum(1 for d in diff if cm(start[d]) != cm(gold[d]) and cm(cats[d]["who"]) == cm(gold[d]))
    brk = sum(1 for d in diff if cm(start[d]) == cm(gold[d]) and cm(cats[d]["who"]) != cm(gold[d]))
    print(f"  改动 {len(diff)} 条：改对 {hit}，改坏 {brk}，净 {s1-s0:+d} 条（{100*s1/len(gold):.2f}%）")

    # E 类：纯拟声 → 无人称
    print("\n=== E 类（纯拟声）改判无人称的效果 ===")
    e_ids = [d for d, v in cats.items() if v["cat"] == "E"]
    e_hit = sum(1 for d in e_ids if cm(start.get(d, "")) != NON and cm(gold[d]) == NON)
    e_brk = sum(1 for d in e_ids if cm(start.get(d, "")) == NON and cm(gold[d]) != NON)
    print(f"  E 类 {len(e_ids)} 条：可修 {e_hit}，会破 {e_brk}，其中起点已是无人称 {sum(1 for d in e_ids if cm(start.get(d,''))==NON)}")
