"""Two-pass candidate verification (v2): propose candidates, then ask a second
model to *choose* among them with evidence.  Deterministic rules only break ties
or veto; they never outvote the verifier.

Pass 1 (propose, model A = deepseek-flash):
    D412|候选1:L123|候选2:L130|候选3
Pass 2 (verify, model B = sensenova-6.9-flash, different family):
    D412|最终标签|L123|不超过20字理由
Fallbacks:
    * no candidates          -> keep base label
    * verifier says AMBIGUOUS -> keep base label
    * label not in candidate set and not the base label -> keep base label
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ANN = pathlib.Path(__file__).resolve().parent
ROOT = ANN.parent
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))

from dataset import build_records, read_lines  # noqa: E402
from labels import resolve_label  # noqa: E402
from sens_client import chat, parse_pipe_lines  # noqa: E402
import verify_guard  # noqa: E402

WORK = ROOT / "work"

PROPOSE_SYSTEM = "你是小说对话标注的复核员。你只输出候选，不做最终决定，不解释。"
PROPOSE_RULES = """读场景原文，为每一句带 [D编号] 的引语列出**说话人候选**。

要求：
1. 每句 2-3 个候选，按可能性从高到低；第一候选是你最相信的。
2. 候选只能用「可用称呼」里的规范称呼，或原文明确出现的职业/身份泛称。
3. 每个候选给一个证据行号，该行必须真的支持这个候选。
4. 若这句不是任何人当场说的（拟声、被谈论的词、纯环境声），第一候选写 无人称引语。
5. 每句一行：D编号|候选1:L行号|候选2:L行号|候选3:L行号
6. 不要表头、解释或空行。"""

VERIFY_SYSTEM = "你是小说对话的终审员。你只输出一行结果，不解释。"
VERIFY_RULES = """下面是一句引语的原文上下文、原标注，以及他人给出的候选。

要求：
1. 依据原文选一个标签；只能从候选或原标注中选。
2. 必须给证据行号，且该行真的支持你的判断；给不出就输出 AMBIGUOUS。
3. 两人快速对答时，盯住引语**紧邻**的发声动作，不要凭整段印象。
4. 若是拟声/被谈论的词/纯环境声，选 无人称引语。
5. 只输出一行：D编号|最终标签|L行号|不超过20字理由"""


def entity_block(registry: dict) -> str:
    rows = []
    for c in registry.get("characters", []):
        alias = "、".join(c.get("unique_aliases") or [])
        rows.append(f"- {c['canonical']}" + (f"（别名：{alias}）" if alias else ""))
    return "\n".join(rows)


def render(lines: list[str], recs: list[dict], lo: int, hi: int) -> str:
    by_line: dict[int, list[int]] = {}
    for r in recs:
        if lo <= r["line"] <= hi:
            by_line.setdefault(r["line"], []).append(r["d"])
    out = []
    for ln in range(lo, hi + 1):
        text = lines[ln - 1]
        for d in by_line.get(ln, []):
            text = re.sub(r"「", f"「[D{d}]", text, count=1)
        out.append(f"L{ln}: {text}")
    return "\n".join(out)


def context(lines: list[str], quote_line: int, radius: int = 10) -> str:
    lo, hi = max(1, quote_line - radius), min(len(lines), quote_line + radius)
    return "\n".join(
        (">> " if k == quote_line else "") + f"L{k}: {lines[k - 1]}" for k in range(lo, hi + 1)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--base-tag", required=True)
    ap.add_argument("--tag", default="cv2")
    ap.add_argument("--prop-model", default="deepseek-flash")
    ap.add_argument("--verify-model", default="sensenova-6.9-flash")
    ap.add_argument("--window", type=int, default=40)
    args = ap.parse_args()

    lines = read_lines(ROOT / "data" / ("novel.txt" if args.volume == 1
                                       else f"volume{args.volume}/novel.txt"))
    recs = build_records(args.volume)
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))

    base = {}
    base_path = ANN / "results" / f"baseline_vol{args.volume}_{args.base_tag}" / "raw_output.txt"
    for line in base_path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                base[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass

    quotes = [r for r in recs if args.start <= r["d"] <= args.end]
    out_rows: dict[int, str] = {}
    log = []

    for i in range(0, len(quotes), args.window):
        chunk = quotes[i:i + args.window]
        lo = max(1, chunk[0]["line"] - 15)
        hi = min(len(lines), chunk[-1]["line"] + 15)
        text = render(lines, recs, lo, hi)
        user = (f"【可用称呼】\n{entity_block(registry)}\n\n"
                f"【场景原文】\n{text}\n\n{PROPOSE_RULES}")
        content, _ = chat(args.prop_model,
                          [{"role": "system", "content": PROPOSE_SYSTEM},
                           {"role": "user", "content": user}],
                          max_tokens=6000, temperature=0.0, timeout=900,
                          tag=f"vol{args.volume}-cand-{lo}-{hi}")
        parsed = {}
        for parts in parse_pipe_lines(content, min_fields=2):
            if not parts[0].upper().startswith("D"):
                continue
            d = int(parts[0][1:])
            cands = []
            for cell in parts[1:]:
                cell = cell.strip()
                if not cell:
                    continue
                sep = ":" if ":" in cell else ("：" if "：" in cell else None)
                name, ev = (cell.split(sep, 1) if sep else (cell, ""))
                cands.append(name.strip())
            parsed[d] = [c for c in cands if c]

        for r in chunk:
            d = r["d"]
            raw_cands = parsed.get(d) or []
            canon = []
            for name in raw_cands:
                c = resolve_label(name, registry) or name
                if c not in canon:
                    canon.append(c)
            cand_text = " / ".join(canon) if canon else "（无）"
            user_v = (f"【原标注】{base.get(d, '')}\n【候选】{cand_text}\n\n"
                      f"【上下文】\n{context(lines, r['line'])}\n\n"
                      f"【目标】D{d}\n\n{VERIFY_RULES}")
            content_v, _ = chat(args.verify_model,
                                [{"role": "system", "content": VERIFY_SYSTEM},
                                 {"role": "user", "content": user_v}],
                                max_tokens=4000, temperature=0.0, timeout=600,
                                tag=f"vol{args.volume}-verify-D{d}")
            picked, ev = None, None
            for parts in parse_pipe_lines(content_v, min_fields=2):
                if not parts[0].upper().startswith("D"):
                    continue
                picked = parts[1].strip()
                ev = parts[2].strip().lstrip("L") if len(parts) > 2 else None
                break
            pc = resolve_label(picked, registry) if picked else None
            allowed = set(canon) | {base.get(d, "")}
            accepted, why = False, "not_allowed"
            if pc and pc != "AMBIGUOUS" and pc in allowed:
                accepted, why = verify_guard.should_accept(
                    pc, base.get(d, ""), r["line"], lines, registry)
            if accepted:
                out_rows[d] = pc
                log.append({"d": d, "base": base.get(d), "chosen": pc, "cands": canon,
                            "evidence": ev, "rule": "verify", "guard": why})
            else:
                out_rows[d] = base.get(d, "")
                log.append({"d": d, "base": base.get(d), "chosen": out_rows[d],
                            "cands": canon, "picked": picked, "rule": "fallback",
                            "guard": why})

    out_dir = ANN / "results" / f"baseline_vol{args.volume}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = []
    for r in recs:
        merged.append(f"D{r['d']:04d}|{out_rows.get(r['d']) or base.get(r['d'], '')}")
    (out_dir / "raw_output.txt").write_text("\n".join(merged) + "\n", encoding="utf-8")
    (out_dir / "candidate_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = sum(1 for d in out_rows if out_rows[d] != base.get(d))
    fb = sum(1 for x in log if x["rule"] == "fallback")
    print(f"vol{args.volume} {args.tag}: rows={len(out_rows)} changed={changed} "
          f"fallback={fb}")


if __name__ == "__main__":
    main()
