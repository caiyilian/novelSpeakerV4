"""Stage A: whole-volume cast extraction (see the design in docs/蜂群第三轮_分层协作方案).

Idea from the user: don't use "either huge context or small windows" — split the
roles.  The huge-context pass is good at *surveying the book* but bad at
*deciding individual lines* (measured: whole-book pass over-corrects by −21).
So use it only to produce a **cast list**: every named entity in the volume,
with the lines where each first appears, aliases, and the scenes they appear in.

That output becomes the candidate pantry for the small-window adjudicator, which
is good at local judgement but blind to who exists.

Output: work/volN/cast_wholebook.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from sens_client import chat, extract_json  # noqa: E402

WORK = D / "work"

SYSTEM = "你是小说结构分析员。你只输出 JSON，不解释。"

RULES = """任务：读完这一整卷小说，产出**全书出场人物表**。

对每个人物给出：
- canonical：规范称呼（优先本名；本名为多段式译名时只取正文中出现最多的一段；
  化名/称号不作规范称呼）
- aliases：其他能唯一指代他的写法（全名、明确化名、称号+名）
- generic：可能指代他但**不唯一**的泛称（职业、性别、年龄、亲属关系）
- first_line：第一次出现的行号
- evidence_line：能证明这个称呼/身份的行号
- scenes：他出现较集中的行号区间（最多 5 个，形如 [开始行, 结束行]）
- role：一句话说明他的身份（如「旅行商人」「米隆商行行长」）

要求：
1. 覆盖全书所有**有名字**的人物，以及**较重要的未具名角色**（如「玛车上的老人」）。
2. 不存在的名字不要编造。拿不准的也列，note 写「存疑」。
3. 只输出 JSON。

输出格式：
{"characters":[{"canonical":"","aliases":[],"generic":[],"first_line":0,
"evidence_line":0,"scenes":[[0,0]],"role":"","note":""}]}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["sensenova-6.9-flash"])
    ap.add_argument("--max-output", type=int, default=16000)
    args = ap.parse_args()

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    whole = "\n".join(f"L{k}: {lines[k-1]}" for k in range(1, len(lines) + 1))
    payload = f"【整卷原文】\n{whole}\n\n{RULES}"

    results = {}
    for model in args.models:
        t0 = time.time()
        content, usage = chat(model,
                              [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": payload}],
                              max_tokens=args.max_output, temperature=0.0,
                              timeout=3600, tag=f"vol{vol}-cast-{model}")
        print(f"  {model}: {round(time.time()-t0,1)}s prompt={usage.get('prompt_tokens')} "
              f"completion={usage.get('completion_tokens')} "
              f"finish={usage.get('_finish_reason')}", flush=True)
        (WORK / "swarm" / f"vol{vol}_cast_{model}.txt").write_text(content, encoding="utf-8")
        try:
            data = extract_json(content)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] {model} JSON 解析失败: {exc}")
            continue
        results[model] = data

    # merge: union by canonical, keep the richer entry
    merged: dict[str, dict] = {}
    for model, data in results.items():
        for c in data.get("characters", []):
            can = (c.get("canonical") or "").strip()
            if not can:
                continue
            cur = merged.get(can)
            if cur is None:
                merged[can] = {**c, "sources": [model]}
            else:
                cur["aliases"] = sorted(set(cur.get("aliases") or []) | set(c.get("aliases") or []))
                cur["generic"] = sorted(set(cur.get("generic") or []) | set(c.get("generic") or []))
                cur.setdefault("scenes", [])
                cur["scenes"] = (cur["scenes"] + (c.get("scenes") or []))[:5]
                cur["sources"].append(model)

    out = WORK / f"vol{vol}" / "cast_wholebook.json"
    out.write_text(json.dumps({"characters": list(merged.values())}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    print(f"vol{vol}: {len(merged)} 个人物 → {out}")


if __name__ == "__main__":
    main()
