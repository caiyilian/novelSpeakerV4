"""A 的失败模式分类统计（E1 设计依据）。

对每卷每轮，把 A 的**实际生效改动**按错误类型分类：
  - 人→无人称
  - 无人称→人
  - 人名A→人名B（互换/改判）
  - 泛称→具名 / 具名→泛称
并区分「改坏（原本正确却被改）」「改对」。附典型样例（带原文上下文）。
"""
import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import parse_pipe_lines
from labels import resolve_label
from dataset import build_records, read_lines
import abc_e2 as e2

W = ROOT / "work"
O = W / "inline"
NON = "无人称引语"


def kind(old: str, new: str) -> str:
    if old == NON and new != NON:
        return "无人称→人"
    if old != NON and new == NON:
        return "人→无人称"
    return "人名A→人名B"


def main():
    allstat = collections.defaultdict(lambda: collections.Counter())
    samples = collections.defaultdict(list)
    for v in (3, 4, 5):
        recs = build_records(v)
        byd = {r["d"]: r for r in recs}
        lines = read_lines(ROOT / "data" / f"volume{v}/novel.txt")
        gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{v}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
        reg = json.loads((W / f"vol{v}/registry.json").read_text(encoding="utf-8"))
        cm = lambda x: resolve_label(x, reg) or x
        start = e2.load_start(v)
        # 统计起点标签里泛称 / 具名的分布，用于判定"泛称→具名"
        for run in (1, 2, 3):
            a = (O / f"vol{v}_fix{run}_A.txt")
            if not a.exists():
                continue
            diffs, nl, ne = e2.parse_a_diff(a.read_text(encoding="utf-8"), start)
            for it in diffs:
                d = it["d"]
                k = kind(it["old"], it["new"])
                was_ok = cm(it["old"]) == cm(gold[d])
                after_ok = cm(it["new"]) == cm(gold[d])
                tag = "改坏" if (was_ok and not after_ok) else ("改对" if (not was_ok and after_ok) else "无变化(等价)")
                allstat[(v, run)][(k, tag)] += 1
                if tag == "改坏" and len(samples[k]) < 3:
                    rec = byd[d]
                    ln = rec["line"]
                    ctx = " / ".join(lines[max(0, ln - 3):ln - 1])
                    samples[k].append((v, run, d, ln, it["old"], it["new"], it["a_reason"],
                                       ctx[-120:], rec["quote"][:40], gold[d]))
    print("=== 按轮次的改动类型 × 结果 ===")
    tot = collections.Counter()
    for (v, run), c in sorted(allstat.items()):
        n_chg = sum(c.values())
        n_bad = sum(x for (k, t), x in c.items() if t == "改坏")
        detail = " ".join(f"{k}:{t}={x}" for (k, t), x in sorted(c.items()))
        print(f"vol{v} fix{run}: 改动 {n_chg}, 改坏 {n_bad} ({100*n_bad/max(n_chg,1):.0f}%) | {detail}")
        tot.update(c)
    print("\n=== 汇总（全部 9 轮）===")
    for (k, t), x in sorted(tot.items()):
        print(f"  {k:12s} {t:14s} {x}")
    print("\n=== 典型样例（每类 3 条）===")
    for k, ss in samples.items():
        print(f"\n--- {k} ---")
        for (v, run, d, ln, old, new, reason, ctx, q, g) in ss:
            print(f"  vol{v} fix{run} D{d} L{ln}: {old} → {new}   (答案 {g})")
            print(f"    A理由: {reason}")
            print(f"    上文: …{ctx}")
            print(f"    引语: {q}")


main()
