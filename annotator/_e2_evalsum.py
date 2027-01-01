"""用 eval_cli 的口径批量重评 E2 产物（不自己写 score 函数）。

eval_cli 的 --json 会把正文表格和 JSON 一起打出来，这里截取第一个 '{' 之后的内容。
"""
import json, pathlib, re, subprocess, sys, collections

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
O = ROOT / "work" / "inline"


def eval_one(pred: pathlib.Path, vol: int) -> dict:
    out = subprocess.run(
        [sys.executable, "-m", "annotator.eval_cli", "--pred", str(pred),
         "--vols", str(vol), "--json"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    txt = out.stdout
    i = txt.find("\n{")
    if i < 0:
        raise RuntimeError(f"eval_cli 无 JSON 输出：{txt[-400:]} {out.stderr[-400:]}")
    j = json.loads(txt[i:])
    return j["rows"][0]


def main():
    tags = sys.argv[1:] or ["e2", "e2b"]
    for tag in tags:
        print(f"\n===== tag={tag} =====")
        print(f"{'vol':>4}{'run':>5}{'n':>6}{'严格':>9}{'归属':>9}{'归一后':>9}")
        rows = []
        for v in (3, 4, 5):
            for r in (1, 2, 3):
                p = O / f"vol{v}_{tag}_run{r}_final.json"
                if not p.exists():
                    continue
                d = eval_one(p, v)
                rows.append((v, r, d))
                print(f"{v:>4}{r:>5}{d['n']:>6}{d['strict_pct']:>8.2f}%"
                      f"{d['attribution_pct']:>8.2f}%{d['normalized_pct']:>8.2f}%")
        if rows:
            tn = sum(x[2]["n"] for x in rows)
            for k, nm in (("strict_pct", "严格"), ("attribution_pct", "归属"),
                          ("normalized_pct", "归一后")):
                w = sum(x[2][k] * x[2]["n"] for x in rows) / tn
                print(f"  {nm:6s}加权 {w:.2f}%")
            # 按卷极差（归一后）
            print("  归一后按卷极差：")
            for v in (3, 4, 5):
                c = [x[2]["normalized_pct"] for x in rows if x[0] == v]
                if len(c) > 1:
                    print(f"    vol{v}: {min(c):.2f}~{max(c):.2f}（极差 {max(c)-min(c):.2f}pp）")


main()
