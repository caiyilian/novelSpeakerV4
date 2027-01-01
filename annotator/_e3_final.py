"""从 e3 的 arb 输出 + map 重算五卷 final 标签，落盘供 eval_cli 评。

用途：abc_e3.py 只在差异集上改了标签，final 需与起点合并。
"""
import sys, json, pathlib
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import parse_pipe_lines
from labels import resolve_label
import abc_e3 as e3

W = ROOT / "work"
O = W / "inline"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "e3all"
    for vol in (1, 2, 3, 4, 5):
        mp = O / f"vol{vol}_{tag}_map.json"
        ap = O / f"vol{vol}_{tag}_arb.txt"
        if not mp.exists() or not ap.exists():
            print(f"vol{vol} 缺产物")
            continue
        m = {int(k): v for k, v in json.loads(mp.read_text(encoding="utf-8")).items()}
        reg = json.loads((W / f"vol{vol}/registry.json").read_text(encoding="utf-8"))
        gold = {r["d"]: r["final"] for r in map(json.loads, (
            W / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
        cm = lambda x: resolve_label(x, reg) or x
        start = e3.load_start(vol)
        # 解析判决
        verdict, third = {}, {}
        for p in parse_pipe_lines(ap.read_text(encoding="utf-8"), min_fields=2):
            if not p[0].upper().startswith("D") or not p[0][1:].isdigit():
                continue
            d = int(p[0][1:])
            if d in m:
                verdict[d] = p[1].strip()
                if len(p) > 2:
                    third[d] = p[2].strip()
        final = dict(start)
        fix = brk = 0
        for d, e in m.items():
            v = verdict.get(d)
            if v == "甲":
                chosen = e["a"]
            elif v == "乙":
                chosen = e["b"]
            elif v == "都不对":
                chosen = third.get(d, "")
                if not chosen or chosen == "-":
                    continue
            else:
                continue
            before = cm(start.get(d, "")) == cm(e["gold"])
            final[d] = chosen
            after = cm(chosen) == cm(e["gold"])
            if after and not before:
                fix += 1
            if before and not after:
                brk += 1
        s0 = sum(1 for d, g in gold.items() if cm(start.get(d, "")) == cm(g))
        s1 = sum(1 for d, g in gold.items() if cm(final.get(d, "")) == cm(g))
        (O / f"vol{vol}_{tag}_final.json").write_text(
            json.dumps({str(k): v for k, v in final.items()}, ensure_ascii=False), encoding="utf-8")
        print(f"vol{vol}: 起点 {s0}/{len(gold)}={100*s0/len(gold):.2f}%  →  "
              f"仲裁后 {s1}/{len(gold)}={100*s1/len(gold):.2f}%  净 {s1-s0:+d}  "
              f"(修复 {fix} / 破坏 {brk})")


main()
