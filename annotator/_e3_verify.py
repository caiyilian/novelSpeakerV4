"""逐条核验 e3v2 的 20 条：打印 甲/乙/真值/判决，检查交换逻辑是否正确。"""
import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label
from sens_client import parse_pipe_lines
import abc_e3 as e3

W = ROOT / "work"
O = W / "inline"
vol = 4
gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
cm = lambda x: resolve_label(x, reg) or x
start = e3.load_start(vol)
pa = {int(k): v for k, v in json.loads((O / f"vol{vol}_pureabc_A.json").read_text(encoding="utf-8")).items()}

raw = (O / f"vol{vol}_e3v2_arb.txt").read_text(encoding="utf-8")
verdict = {}
for p in parse_pipe_lines(raw, min_fields=2):
    if p[0].upper().startswith("D") and p[0][1:].isdigit():
        verdict[int(p[0][1:])] = (p[1].strip(), p[2].strip() if len(p) > 2 else "")

print(f"{'D':>5}{'起点':>10}{'纯A':>10}{'答案':>10}{'真值':>8}{'判决':>6}{'选对?':>6}  理由")
ok_n = 0
for d in sorted(verdict):
    s, b, g = start.get(d), pa.get(d), gold.get(d)
    truth = "起点对" if cm(s) == cm(g) else ("A对" if cm(b) == cm(g) else "都错")
    v, why = verdict[d]
    # 判决：甲=起点，乙=A（我们已打乱，但无法复原原序 → 用 verdict 文本直接对比）
    # 先看 verdict 是甲/乙，再把它解析成标签需要打乱信息，这里只能看命中
    hit = "?"
    print(f"{d:>5}{s:>10}{b:>10}{g:>10}{truth:>8}{v:>6}{hit:>6}  {why[:30]}")
print(f"\n共 {len(verdict)} 条")

# 关键：检查"都不对"是否被误解析
print("\n=== 各审判定分布 ===")
print(collections.Counter(v for v, _ in verdict.values()))

# 假设 甲=起点、乙=纯A（即 s1 的第一版口径），看准确率
correct_naive = 0
for d, (v, _) in verdict.items():
    if v == "甲" and cm(start.get(d, "")) == cm(gold[d]):
        correct_naive += 1
    elif v == "乙" and cm(pa.get(d, "")) == cm(gold[d]):
        correct_naive += 1
print(f"按「甲=起点、乙=纯A」口径，选对 {correct_naive}/{len(verdict)} = {100*correct_naive/len(verdict):.0f}%")
