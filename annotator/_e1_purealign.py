"""E1 替代路线：A 从零标注（不看当前标注）→ 与起点差异对齐。

动机（来自 E1 v1/v2 失败的诊断）：
  E1 让 A "只看结构、不判断对错"，结果 A 在 98.5% 的条目上直接抄当前标注
  （who == 起点标注 1523/1561），who != 起点只有 24 条、其中只对 3 条。
  → 取消"判断对错"这项任务，等于取消了模型思考的动机，它变成照抄。

而 `docs/纯ABC方案_2027-01-01.md` 显示：**A 从零标注（不给任何初始标签）能到 95.5%**。
所以换一条路：让 A 在"看不见现有标注"的条件下独立标一遍，再与起点对齐差异。
这样 A 必须自己判断每一条，没有可抄的锚点。

本脚本离线复用已有 pureabc 产物，零成本先测上限。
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


def main():
    print(f"{'vol':>4}{'条数':>6}{'起点':>8}{'纯A':>8}{'差异条数':>9}{'差异中真错':>11}{'差异精确率':>10}"
          f"{'互认率':>8}")
    tot = collections.Counter()
    for vol in (1, 2, 3, 4, 5):
        gold = {r["d"]: r["final"] for r in map(json.loads, (W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
        reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
        cm = lambda x: resolve_label(x, reg) or x
        start = load_start(vol)
        pa = {int(k): v for k, v in json.loads((O / f"vol{vol}_pureabc_A.json").read_text(encoding="utf-8")).items()}
        n = len(gold)
        errs = {d for d, g in gold.items() if cm(start.get(d, "")) != cm(g)}
        diff = [d for d in gold if d in pa and pa.get(d) and cm(pa[d]) != cm(start.get(d, ""))]
        diff_err = [d for d in diff if d in errs]
        # A 在差异点上的正确率
        diff_right = sum(1 for d in diff if cm(pa[d]) == cm(gold[d]))
        # 互认率：起点与纯A一致的比例
        agree = sum(1 for d in gold if d in pa and pa.get(d) and cm(pa[d]) == cm(start.get(d, "")))
        s0 = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
        sA = sum(1 for d, g in gold.items() if d in pa and pa.get(d) and cm(pa[d]) == cm(g))
        print(f"{vol:>4}{n:>6}{100*s0/n:>7.2f}%{100*sA/n:>7.2f}%{len(diff):>9}{len(diff_err):>11}"
              f"{100*len(diff_err)/max(len(diff),1):>9.1f}%{100*agree/n:>7.1f}%")
        tot["n"] += n
        tot["s0"] += s0
        tot["sA"] += sA
        tot["diff"] += len(diff)
        tot["diff_err"] += len(diff_err)
        tot["diff_right"] += diff_right
        tot["agree"] += agree
        tot["errs"] += len(errs)

    n = tot["n"]
    print(f"\n=== 五卷汇总 ===")
    print(f"起点 {100*tot['s0']/n:.2f}%   纯A {100*tot['sA']/n:.2f}%   互认 {100*tot['agree']/n:.1f}%")
    print(f"差异 {tot['diff']} 条，其中起点真错 {tot['diff_err']} 条 "
          f"→ **差异精确率 {100*tot['diff_err']/tot['diff']:.1f}%**（起点总真错 {tot['errs']} 条，"
          f"差异覆盖了 {100*tot['diff_err']/tot['errs']:.1f}%）")
    print(f"差异点上 A 侧正确 {tot['diff_right']} 条（{100*tot['diff_right']/tot['diff']:.1f}%）")

    # 差异集的精确构成
    print(f"\n=== 差异集的精确构成（五卷合计 {tot['diff']} 条）===")
    X = tot["diff_right"]                      # A 对 → 起点必错（差异点两者不同，不可能都对）
    Z = tot["diff_err"] - X                    # 起点错且 A 也错
    Y = tot["diff"] - X - Z                    # 起点对而 A 错
    print(f"  起点对、A 错（采纳 A = 破坏） : {Y} 条 ({100*Y/tot['diff']:.1f}%)")
    print(f"  起点错、A 对（采纳 A = 修正） : {X} 条 ({100*X/tot['diff']:.1f}%)")
    print(f"  两者都错                      : {Z} 条 ({100*Z/tot['diff']:.1f}%)")
    print(f"  → 盲采纳 A 的净效果 {X}-{Y} = {X-Y:+d} 条（灾难）")
    print(f"  → 完美仲裁器的上限 = +{X} 条")
    print(f"\n  起点真错 {tot['errs']} 条中：进入差异集 {tot['diff_err']} 条 "
          f"({100*tot['diff_err']/tot['errs']:.1f}%)，"
          f"未进入（与 A 共识犯错）{tot['errs']-tot['diff_err']} 条")
    print(f"\n  **候选池性价比**：精确率 {100*tot['diff_err']/tot['diff']:.1f}% "
          f"vs 全卷 {100*tot['errs']/n:.1f}% → 提升 "
          f"{(tot['diff_err']/tot['diff'])/(tot['errs']/n):.1f} 倍")


main()
