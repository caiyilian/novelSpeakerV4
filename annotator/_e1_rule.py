"""全局验证「禁止 人名→无人称」这条单向规则。

来自 vol4 差异集的方向分解：人名→无人称 净 −35，人名A→人名B 净 +2。
若这条规则在五卷上普遍成立，它就是本项目的最高性价比单条改动。

零成本：复用已有纯A 产物。
"""
import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from labels import resolve_label

W = ROOT / "work"
O = W / "inline"
NON = "无人称引语"


def load_start(vol):
    out = {}
    for line in (ROOT / "annotator/results" / f"baseline_vol{vol}_final" / "raw_output.txt").read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
    return out


tot = collections.Counter()
print(f"{'vol':>4}{'差异':>6}{'人名→无人称':>11}{'其中破坏':>9}{'其中修正':>9}"
      f"{'人名A→B':>9}{'其中修正':>9}{'其中破坏':>9}")
for vol in (1, 2, 3, 4, 5):
    gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
    reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
    cm = lambda x: resolve_label(x, reg) or x
    start = load_start(vol)
    pa = {int(k): v for k, v in json.loads((O / f"vol{vol}_pureabc_A.json").read_text(encoding="utf-8")).items()}
    diff = [d for d in gold if d in pa and pa.get(d) and cm(pa[d]) != cm(start.get(d, ""))]

    to_non = [d for d in diff if cm(start.get(d, "")) != NON and cm(pa[d]) == NON]
    to_name = [d for d in diff if cm(start.get(d, "")) != NON and cm(pa[d]) != NON]
    n2n_brk = sum(1 for d in to_non if cm(start.get(d, "")) == cm(gold[d]))
    n2n_fix = sum(1 for d in to_non if cm(start.get(d, "")) != cm(gold[d]) and cm(pa[d]) == cm(gold[d]))
    nm_fix = sum(1 for d in to_name if cm(start.get(d, "")) != cm(gold[d]) and cm(pa[d]) == cm(gold[d]))
    nm_brk = sum(1 for d in to_name if cm(start.get(d, "")) == cm(gold[d]))
    print(f"{vol:>4}{len(diff):>6}{len(to_non):>11}{n2n_brk:>9}{n2n_fix:>9}"
          f"{len(to_name):>9}{nm_fix:>9}{nm_brk:>9}")
    for k, v in (("diff", len(diff)), ("to_non", len(to_non)), ("n2n_brk", n2n_brk),
                 ("n2n_fix", n2n_fix), ("to_name", len(to_name)), ("nm_fix", nm_fix),
                 ("nm_brk", nm_brk)):
        tot[k] += v

print(f"\n=== 五卷汇总 ===")
print(f"差异集 {tot['diff']} 条")
print(f"┌ 人名→无人称 : {tot['to_non']} 条，破坏 {tot['n2n_brk']}、修正 {tot['n2n_fix']}"
      f" → 净 {tot['n2n_fix']-tot['n2n_brk']:+d}")
print(f"└ 人名A→人名B : {tot['to_name']} 条，修正 {tot['nm_fix']}、破坏 {tot['nm_brk']}"
      f" → 净 {tot['nm_fix']-tot['nm_brk']:+d}")
print(f"   合计（盲采纳） 净 {tot['n2n_fix']+tot['nm_fix']-tot['n2n_brk']-tot['nm_brk']:+d}")
print(f"\n*** 若禁止「人名→无人称」、只允许「人名A→人名B」：净 {tot['nm_fix']-tot['nm_brk']:+d} 条 ***")
print(f"    相对盲采纳的改善：{(tot['nm_fix']-tot['nm_brk']) - (tot['n2n_fix']+tot['nm_fix']-tot['n2n_brk']-tot['nm_brk']):+d} 条")
