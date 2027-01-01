"""离线干跑：把 A 的历史输出喂给 evidence_verifier，看能拦掉多少错。

⚠️ **这个脚本的结论已于 2027-01-01 被证伪，不要引用它的数字。**

原因（sota-researcher 的任务2 实测）：
本脚本把 A 的**理由文本**当 span（如 `被当作罗伦斯嘀咕引述的句子`），
里面「罗伦斯」后紧贴「嘀咕」，于是 V2 的 2 字窗口命中 → 拦下 100%。

但真跑时 span 是**原文逐字摘录**（`罗伦斯暗自嘀咕说：「原来是这么回事。」`），
「嘀咕」前面还有「暗自」，窗口失效 → Verifier 只拦下 2/78。

即：100% 拦截率是"用理由当证据"这个构造的伪影，不是真实的校验效果。
保留本脚本仅作为历史记录；真实评估请用 `tests/test_novellib.py` 的构造用例。
"""
from __future__ import annotations

import json
import pathlib
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
sys.path.insert(0, str(ANN))
from dataset import ROOT as D, read_lines, build_records  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import parse_pipe_lines  # noqa: E402
from evidence_verifier import UNPERSON, verify  # noqa: E402

WORK = D / "work"


def load_start(vol: int) -> dict[int, str]:
    out = {}
    p = ANN / "results" / f"baseline_vol{vol}_final" / "raw_output.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()
            except ValueError:
                pass
    return out


def main() -> None:
    vol = 4
    tag = "rulfix"
    full = "\n".join(read_lines(D / "data" / f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    quote_of = {}
    for r in recs:
        q = r.get("quote") or ""
        quote_of[int(r["d"])] = q.strip().strip("「」『』")

    gold = {r["d"]: r["final"] for r in map(json.loads, (
        WORK / f"vol{vol}/final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines())}
    reg = json.loads((WORK / f"vol{vol}" / "registry.json").read_text(encoding="utf-8"))
    names = [c["canonical"] for c in reg.get("characters", [])]

    def cm(x: str) -> str:
        return resolve_label(x, reg) or x

    start = load_start(vol)
    rows = parse_pipe_lines((WORK / "inline" / f"vol{vol}_{tag}_A.txt").read_text(
        encoding="utf-8"), min_fields=3)

    kept_good = kept_bad = blocked_good = blocked_bad = unchanged = 0
    blocked_samples: list[tuple[int, str, str]] = []
    for parts in rows:
        if not parts[0].upper().startswith("D"):
            continue
        try:
            d = int(parts[0][1:])
        except ValueError:
            continue
        lab = parts[1].strip()
        reason = parts[2].strip() if len(parts) > 2 else ""

        # 从理由里猜证据类型：含"拟声/声"→环境声；含"心想/内心"→心想；
        # 含"所谓/这句/引述/谈论"→引用非对话；含"说/道/回答/嘀咕"→发声动作
        if any(k in reason for k in ("拟声", "声响", "声音")):
            ev = "环境声"
        elif any(k in reason for k in ("心想", "内心", "心中")):
            ev = "心想"
        elif any(k in reason for k in ("所谓", "这句", "引述", "谈论", "词句", "称呼")):
            ev = "引用非对话"
        elif any(k in reason for k in ("说", "道", "回答", "嘀咕")):
            ev = "发声动作"
        else:
            ev = "无直接证据"

        # 只统计**真正改变了标签**的条目。
        # 若 A 输出的标签与起点相同（常见：起点就是无人称，A 又写无人称），
        # 那不是"改动"，校验器拦不拦它没有意义。
        if cm(lab) == cm(start.get(d, "@@")):
            unchanged += 1
            continue

        # 把理由里的名字片段当 span（真实运行时模型会给原文摘录）
        v = verify(d, lab, ev, reason, full, names,
                   quote=quote_of.get(d, ""))
        is_bad = cm(lab) != cm(gold.get(d, "@@"))
        if v.accept:
            if is_bad:
                kept_bad += 1
            else:
                kept_good += 1
        else:
            if is_bad:
                blocked_bad += 1
                if len(blocked_samples) < 6:
                    blocked_samples.append((d, lab, v.reason))
            else:
                blocked_good += 1

    tot = kept_bad + kept_good + blocked_bad + blocked_good
    print(f"vol{vol} A 输出 {len(rows)} 行；其中标签未变 {unchanged} 条，真改动 {tot} 条")
    print()
    print(f"  校验器拦截的坏改动 : {blocked_bad}")
    print(f"  校验器放过的坏改动 : {kept_bad}")
    print(f"  校验器拦截的好改动 : {blocked_good}  ← 误杀")
    print(f"  校验器放过的好改动 : {kept_good}")
    print()
    if blocked_bad + kept_bad:
        rec = blocked_bad / (blocked_bad + kept_bad)
        print(f"  坏改动拦截率 {100*rec:.1f}%")
    if blocked_bad + blocked_good:
        prec = blocked_bad / (blocked_bad + blocked_good)
        print(f"  拦截精确率 {100*prec:.1f}%（拦下的里面有多少是真坏）")
    print()
    print("拦截样例：")
    for d, lab, why in blocked_samples:
        print(f"  D{d} → {lab}: {why}")


if __name__ == "__main__":
    main()
