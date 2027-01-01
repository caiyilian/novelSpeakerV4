"""离线重算：修正 D 类的归属口径。

发现：答案口径下 "叙述字幕" 类条目 **归给主体**（D101→赫萝、D377→艾凡），
      只有真正的纯拟声（E 类）才是无人称。
      A_RULES 规则 2 第三条把两者混为一谈 —— 这是 A 一直失败的根因。

本脚本不再改模型输出，只用两套映射对比：
  M1（旧）：D/E → 无人称                  ← 错误口径
  M2（新）：D → 用 A 给的 who（需非 -）；E → 无人称
不重跑模型，纯离线。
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

cats = {int(k): v for k, v in json.loads((O / f"vol{vol}_e1_cats.json").read_text(encoding="utf-8")).items()}
n = len(gold)

def score(lab):
    return sum(1 for d, g in gold.items() if lab.get(d) and cm(lab[d]) == cm(g))


def apply_map(mode):
    out = dict(start)
    changed = []
    no_who = 0
    for d, v in cats.items():
        if d not in start:
            continue
        cat = v["cat"]
        who = v["who"]
        if mode == "M1":
            if cat in ("D", "E"):
                new = NON
            elif cat in ("A", "B", "C"):
                new = who if who not in ("-", "") else start[d]
            else:
                continue
        else:  # M2
            if cat == "E":
                new = NON
            elif cat in ("A", "B", "C", "D"):
                if who in ("-", ""):
                    if cat == "D":
                        no_who += 1     # D 类但 A 没给 who → 保留原标注
                        continue
                    new = start[d]
                else:
                    new = who
            else:
                continue
        if new and new != start[d]:
            changed.append((d, start[d], new, cat))
            out[d] = new
    return out, changed, no_who

for mode, nm in (("M1", "旧映射 D/E→无人称"), ("M2", "新映射 D→who, 仅 E→无人称")):
    out, changed, no_who = apply_map(mode)
    hit = sum(1 for d, o, nw, _ in changed if cm(start[d]) != cm(gold[d]) and cm(nw) == cm(gold[d]))
    broke = sum(1 for d, o, nw, _ in changed if cm(start[d]) == cm(gold[d]) and cm(nw) != cm(gold[d]))
    s0, s1 = score(start), score(out)
    print(f"\n=== {nm} ===")
    print(f"  起点 {100*s0/n:.2f}% → {100*s1/n:.2f}%  净 {s1-s0:+d} 条")
    print(f"  改动 {len(changed)}：改对 {hit}，改坏 {broke}，破坏率 {100*broke/max(len(changed),1):.1f}%")
    if no_who:
        print(f"  （D 类无 who 被跳过 {no_who} 条）")
    dirs = collections.Counter()
    for d, o, nw, cat in changed:
        k = ("人→无人称" if nw == NON else ("无人称→人" if o == NON else "人名A→B"))
        dirs[f"{cat}|{k}"] += 1
    print(f"  方向：{dict(dirs)}")
    ok = (s1 - s0) > 0 and broke / max(len(changed), 1) < 0.15
    print(f"  → 判定：{'✅ 通过' if ok else '❌ 未通过'}")

# 仅看 D 类：A 判 D 的条目的 who 是否正确
print("\n=== D 类细分（A 判 D 的 59 条）===")
ids = [d for d, v in cats.items() if v["cat"] == "D"]
has_who = [d for d in ids if cats[d]["who"] not in ("-", "")]
print(f"A 给 D 类填了 who 的：{len(has_who)}/{len(ids)}")
if has_who:
    good = sum(1 for d in has_who if cm(cats[d]["who"]) == cm(gold[d]))
    print(f"  填了 who 的那些，who 与答案一致：{good}/{len(has_who)} = {100*good/len(has_who):.0f}%")
    print(f"  样例：")
    for d in has_who[:8]:
        print(f"    D{d}: A的who={cats[d]['who']}  答案={gold[d]}  依据={cats[d]['ev'][:40]}")
