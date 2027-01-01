"""核对 relations.json 候选集的覆盖情况。

关键：候选集对"选错人"和"该判无人称"的覆盖率不同，
硬白名单会锁死一部分条目 → 必须用软先验。
"""
import json, pathlib, sys, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label

W = ROOT / "work"
NON = "无人称引语"


def load_start(vol):
    out = {}
    for line in (ROOT / "annotator/results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
    return out


print(f"{'vol':>4}{'条数':>6}{'场景':>5}{'覆盖':>7}{'起点在集':>9}{'答案在集':>9}"
      f"{'真错数':>7}{'真错起点在集':>12}{'真错答案在集':>12}{'答案=无人称':>11}")
tot = collections.Counter()
for vol in (1, 2, 3, 4, 5):
    rp = W / f"vol{vol}/relations.json"
    if not rp.exists():
        print(f"{vol:>4}  缺 relations.json")
        continue
    rel = json.loads(rp.read_text(encoding="utf-8"))
    scenes = rel.get("scenes") or []
    gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
    cm = lambda x: resolve_label(x, reg) or x
    start = load_start(vol)
    belong = {}
    for s in scenes:
        ps = [cm(x) for x in s.get("participants", [])]
        for d in range(s["d_start"], s["d_end"] + 1):
            belong[d] = ps
    n = len(gold)
    cov = sum(1 for d in gold if d in belong)
    inp = sum(1 for d in gold if cm(start.get(d, "")) in belong.get(d, [NON]))
    ina = sum(1 for d in gold if cm(gold[d]) in belong.get(d, [NON]))
    errs = [d for d, g in gold.items() if cm(start.get(d, "")) != cm(g)]
    e_s = sum(1 for d in errs if cm(start.get(d, "")) in belong.get(d, []))
    e_a = sum(1 for d in errs if cm(gold[d]) in belong.get(d, []))
    non_ans = sum(1 for d in errs if cm(gold[d]) == NON)
    print(f"{vol:>4}{n:>6}{len(scenes):>5}{cov:>7}{100*inp/n:>8.1f}%{100*ina/n:>8.1f}%"
          f"{len(errs):>7}{e_s:>12}{e_a:>12}{non_ans:>11}")
    for k, v in (("n", n), ("cov", cov), ("inp", inp), ("ina", ina), ("errs", len(errs)),
                 ("e_s", e_s), ("e_a", e_a), ("non_ans", non_ans)):
        tot[k] += v

print(f"\n=== 五卷汇总 ===")
print(f"总条数 {tot['n']}，场景覆盖 {tot['cov']} ({100*tot['cov']/tot['n']:.1f}%)")
print(f"起点标签在候选集内 {tot['inp']} ({100*tot['inp']/tot['n']:.1f}%)")
print(f"答案在候选集内     {tot['ina']} ({100*tot['ina']/tot['n']:.1f}%)")
print(f"起点真错 {tot['errs']} 条：")
print(f"  起点标签在候选集内 {tot['e_s']} ({100*tot['e_s']/tot['errs']:.1f}%)  ← 硬白名单会锁死的")
print(f"  答案在候选集内     {tot['e_a']} ({100*tot['e_a']/tot['errs']:.1f}%)")
print(f"  其中答案=无人称的 {tot['non_ans']} ({100*tot['non_ans']/tot['errs']:.1f}%)  ← 候选集对它覆盖 0%")
print(f"\n*** 结论：候选集对「答案」的覆盖 {100*tot['e_a']/tot['errs']:.1f}% <100% "
      f"→ 必须允许模型说「都不对」，不能硬白名单 ***")
