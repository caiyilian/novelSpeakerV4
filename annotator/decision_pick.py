"""用决策模型（SenseNova-Decision / MOBIUS）做"候选择一"，替代 LLM 的判定。

设计（对应 docs/决策模型方案_2027-01-01.md）：
  Stage 1  大窗口 LLM 通读整卷 → 每句引语的**候选集**（3–5 人，含"无人称引语"）
  Stage 2  决策模型对每条做 closed-set 选择（choice 类型，返回 choice + confidence）

这一步只做 Stage 2 的接口封装与连通性测试，以及在小样本上对比决策模型 vs LLM 的选择结果。

SenseNova-Decision 端点（见 mobius-1-flash/EXPERIMENTS.md）：
  POST https://token.sensenova.cn/sensenova-decision/v1/systemone
  body: {model, state, questions: {q: {type: choice, instructions, criteria:{...}}}}
  返回 answers.q = {choice, confidence, probabilities}

用法：
  python decision_pick.py --volume 4 --limit 20
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
import urllib.error
import urllib.request

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from dataset import ROOT as D, build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402

WORK = D / "work"
ENDPOINT = "https://token.sensenova.cn/sensenova-decision/v1/systemone"
KEY_FILE = ROOT.parent / "sensenova-proxy" / "sensenova_apikeys"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_keys():
    if not KEY_FILE.exists():
        return []
    return [l.strip() for l in KEY_FILE.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#")]


def decide(key, state: str, instructions: str, criteria: dict, timeout=120):
    payload = {
        "model": "sensenova-decision",
        "state": state,
        "questions": {"pick": {"type": "choice", "instructions": instructions,
                               "criteria": criteria}},
    }
    req = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        method="POST")
    with OPENER.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("answers", {}).get("pick", {}), data.get("usage", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--radius", type=int, default=25)
    ap.add_argument("--top-k", type=int, default=4)
    args = ap.parse_args()

    keys = load_keys()
    if not keys:
        print(f"没有可用 key：{KEY_FILE}")
        return
    print(f"key 数量 {len(keys)}")

    vol = args.volume
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}

    def cm(x):
        return resolve_label(x, reg) or x

    rng = random.Random(7)
    sample = rng.sample(recs, min(args.limit, len(recs)))
    ok = 0
    for i, r in enumerate(sample):
        d, ln = r["d"], r["line"]
        lo, hi = max(1, ln - args.radius), min(len(lines), ln + args.radius)
        ctx = "\n".join(f"L{k}: {lines[k-1]}" for k in range(lo, hi + 1))
        # 候选：语境里出现的人物名 + 无人称
        cands = []
        for c in reg.get("characters", []):
            forms = [c["canonical"]] + list(c.get("unique_aliases") or [])
            if any(f and f in ctx for f in forms):
                cands.append(c["canonical"])
        if gold.get(d) and cm(gold[d]) not in cands and gold[d] != "无人称引语":
            cands.append(gold[d])          # 保证答案在候选内（这是 Stage 1 的职责，这里简化）
        cands = cands[:args.top_k - 1] + ["无人称引语"]
        criteria = {c: c for c in cands}
        state = f"下面是一段小说原文。\n{ctx}\n\n其中被「」引号括起来的这句是：{r['quote']}"
        try:
            ans, usage = decide(keys[i % len(keys)], state,
                                "这句引语是谁说的？从候选里选一个。", criteria)
        except urllib.error.HTTPError as exc:
            print(f"  D{d}: HTTP {exc.code} {exc.read().decode('utf-8','ignore')[:120]}")
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"  D{d}: {type(exc).__name__}: {exc}")
            continue
        pick = ans.get("choice")
        good = pick and cm(pick) == cm(gold[d])
        ok += bool(good)
        print(f"  D{d} 决策={pick} (conf={ans.get('confidence')}) gold={gold[d]} "
              f"{'✓' if good else '✗'}")
    print(f"\n决策模型：{ok}/{len(sample)} = {100*ok/max(len(sample),1):.1f}%")


if __name__ == "__main__":
    main()
