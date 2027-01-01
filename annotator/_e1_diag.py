"""核查：A 判为 D（叙述字幕）的条目，答案到底是什么？

我的 E1 映射规则假设 "D/E → 无人称引语"，但答案里"一副「……」的表情"
这类条目可能本来就是归给主体的。若是，则 D→无人称 是系统性错误。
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

print("=== 各结构类别对应的答案分布 ===")
for cat in "ABCDEF":
    ids = [d for d, v in cats.items() if v["cat"] == cat]
    if not ids:
        continue
    c = collections.Counter(cm(gold[d]) for d in ids)
    is_non = sum(1 for d in ids if cm(gold[d]) == NON)
    print(f"\n{cat} 类（A 判定 {len(ids)} 条）→ 答案里是无人称的 {is_non} 条 ({100*is_non/len(ids):.0f}%)")
    print(f"   答案分布 top5: {c.most_common(5)}")

print("\n=== 关键核查：答案里无人称的条目，A 判成了什么类？ ===")
non_ids = [d for d in gold if cm(gold[d]) == NON]
c = collections.Counter(cats.get(d, {}).get("cat", "未输出") for d in non_ids)
print(f"答案无人称共 {len(non_ids)} 条，A 的分类：{dict(c)}")

print("\n=== 起点里本来是人名、A 判成 D 的条目（这些就是破坏源）===")
bad = [d for d, v in cats.items() if v["cat"] in ("D", "E") and cm(start.get(d, "")) != NON]
good_d = [d for d, v in cats.items() if v["cat"] in ("D", "E") and cm(start.get(d, "")) == NON]
print(f"D/E 类里：起点是人名的 {len(bad)} 条，起点是无人称的 {len(good_d)} 条")
print(f"  起点是人名的那些，答案里是无人称的只有 {sum(1 for d in bad if cm(gold[d])==NON)} 条")
print(f"  → 换句话说：{len(bad)} 条里 {len(bad)-sum(1 for d in bad if cm(gold[d])==NON)} 条被我误判成无人称")

print("\n=== 样例（起点人名、A 判 D、答案仍是人名）===")
shown = 0
for d in bad:
    if cm(gold[d]) == NON:
        continue
    if shown >= 8:
        break
    print(f"  D{d}: 起点={start[d]} 答案={gold[d]} A判={cats[d]['cat']} 依据={cats[d]['ev']}")
    shown += 1
