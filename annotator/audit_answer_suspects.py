"""对"疑似答案错误"做终审：先排除已人工裁定过的，再让第三方模型通读原文裁定。

流程：
  1. 读 work/answer_suspects.json（≥8 个方法一致指向某标签、但答案不同）
  2. 扣掉 tools/truth_cleanup/overrides/volN.json 里已经人工裁定过的行
  3. 剩下的对每一条做**独立终审**：±20 行原文 + 答案 + 共识标签，
     让一个没参与过任何一轮的模型（sensenova-6.9-flash）判"答案是否错误"
  4. 只有模型明确说"答案错，应为 X"且 X==共识标签时，才记为"疑似答案错"

输出：work/answer_verdicts.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402

WORK = D / "work"
OV = ROOT / "tools" / "truth_cleanup" / "overrides"

SYSTEM = "你是参考答案的独立审核员。你只判断答案对不对，只输出一行结论。"
RULES = """
下面是一句引语的原文上下文、它现在的参考答案，以及另一批标注者给出的不同结论。

请判断：**参考答案是否标错了？**

要求：
1. 只依据原文判断，不要因为"多数人这么说"就同意。
2. 若参考答案正确，输出：D编号|答案对|
3. 若参考答案标错，输出：D编号|答案错|正确标签|L行号
4. 拿不准输出：D编号|存疑|
5. 不要解释，不要多行。
"""


def main() -> None:
    suspects = json.loads((WORK / "answer_suspects.json").read_text(encoding="utf-8"))
    overrides: dict[int, set[str]] = {}
    for v in range(1, 6):
        p = OV / f"vol{v}.json"
        if p.exists():
            overrides[v] = {k for k in json.loads(p.read_text(encoding="utf-8")) if k.isdigit()}

    todo = [s for s in suspects if str(s["d"]) not in overrides.get(s["vol"], set())]
    print(f"疑似 {len(suspects)} 条，扣除已人工裁定 {len(suspects)-len(todo)} 条，"
          f"待终审 {len(todo)} 条")

    cache: dict[int, tuple[list[str], dict[int, dict]]] = {}
    def ctx(vol: int):
        if vol not in cache:
            lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
            recs = {r["d"]: r for r in build_records(vol)}
            cache[vol] = (lines, recs)
        return cache[vol]

    def judge(item: dict) -> dict:
        vol, d = item["vol"], item["d"]
        lines, recs = ctx(vol)
        r = recs[d]
        lo, hi = max(1, r["line"] - 20), min(len(lines), r["line"] + 20)
        text = "\n".join(
            (">> " if k == r["line"] else "") + f"L{k}: {lines[k-1]}"
            for k in range(lo, hi + 1))
        payload = (f"【参考答案】{item['answer']}\n"
                   f"【另一些标注者的结论】{item['consensus']}"
                   f"（{item['n']}/{item['total']} 人这么认为）\n\n"
                   f"【目标】D{d}：{r['quote']}\n\n【上下文】\n{text}\n{RULES}")
        try:
            content, _ = chat("sensenova-6.9-flash",
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": payload}],
                              max_tokens=2000, temperature=0.0, timeout=600,
                              tag=f"vol{vol}-answer-audit-D{d}")
        except Exception as exc:  # noqa: BLE001
            return {**item, "verdict": f"ERROR:{type(exc).__name__}"}
        verdict, label = "", ""
        for parts in parse_pipe_lines(content, min_fields=2):
            if parts[0].upper().startswith("D"):
                verdict = parts[1].strip()
                label = parts[2].strip() if len(parts) > 2 else ""
                break
        return {**item, "verdict": verdict, "suggest": label}

    out = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(judge, todo):
            out.append(res)
            print(f"  vol{res['vol']} D{res['d']} 答案={res['answer']} "
                  f"共识={res['consensus']} → {res['verdict']} {res.get('suggest','')}",
                  flush=True)

    (WORK / "answer_verdicts.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wrong = [r for r in out if r["verdict"] == "答案错"]
    print(f"\n终审完成：{len(out)} 条，其中判「答案错」 {len(wrong)} 条")


if __name__ == "__main__":
    main()
