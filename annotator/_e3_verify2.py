"""核验 e3v3：用落盘的 map 逐条重算，检查计分是否自洽。

教训：产物与声明不匹配是本项目已撤回一次结论的原因，必须逐条核对。
"""
import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label
from sens_client import parse_pipe_lines

W = ROOT / "work"
O = W / "inline"
vol, tag = 4, "e3v3"
m = {int(k): v for k, v in json.loads((O / f"vol{vol}_{tag}_map.json").read_text(encoding="utf-8")).items()}
raw = (O / f"vol{vol}_{tag}_arb.txt").read_text(encoding="utf-8")
verdict = {}
for p in parse_pipe_lines(raw, min_fields=2):
    if p[0].upper().startswith("D") and p[0][1:].isdigit():
        verdict[int(p[0][1:])] = p[1].strip()

reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
cm = lambda x: resolve_label(x, reg) or x

print(f"{'D':>5}{'甲':>10}{'乙':>10}{'起点':>10}{'答案':>10}{'真值':>8}{'判':>5}{'选到':>10}{'对?':>4}")
fixed = 0
broke = 0
n_nodecide = 0
rows = []
for d in sorted(m):
    e = m[d]
    v = verdict.get(d)
    if v == "甲":
        chosen = e["a"]
    elif v == "乙":
        chosen = e["b"]
    else:
        chosen = None
        n_nodecide += 1
    before_ok = cm(e["start"]) == cm(e["gold"])
    after_ok = cm(chosen) == cm(e["gold"]) if chosen is not None else before_ok
    if chosen is not None:
        if after_ok and not before_ok:
            fixed += 1
        if before_ok and not after_ok:
            broke += 1
    elif v is None:
        n_nodecide += 1
    rows.append((d, e, v, chosen, before_ok, after_ok))

for (d, e, v, chosen, b, a) in rows:
    mark = ""
    if chosen is not None:
        if a and not b:
            mark = "修复"
        elif b and not a:
            mark = "破坏"
        elif a and b:
            mark = "不变(两边都对?)"
    print(f"{d:>5}{e['a']:>10}{e['b']:>10}{e['start']:>10}{e['gold']:>10}"
          f"{e['truth']:>8}{str(v):>5}{str(chosen):>10}{mark:>4}")

print(f"\n判决覆盖 {len(verdict)}/{len(m)}")
print(f"未做决定 {n_nodecide}")
print(f"修复 {fixed}，破坏 {broke}，净 {fixed-broke:+d}")
print(f"\n=== 两档准确率（复算）===")
t = collections.defaultdict(lambda: [0, 0])
for (d, e, v, chosen, b, a) in rows:
    t[e["truth"]][1] += 1
    if chosen is not None and a:
        t[e["truth"]][0] += 1
for k, (ok, n) in t.items():
    print(f"  {k}: {ok}/{n} = {100*ok/n:.0f}%")
