"""Two-pass candidate verification prototype (vol-level, slice friendly).

Пass 1 (propose): for each queued quote, the model enumerates 2-3 CANDIDATE
speakers with one line of evidence each.  Cramming alternatives into one call is
what the TPM-rich / RPM-poor budget wants.

Pass 2 (verify): a small set of deterministic rules scores the candidates:
  * +3  candidate's name (or unique alias) appears within ±2 lines of the quote
  * +2  candidate is the first name after the previous speaker's turn
  * +1  candidate appears in the surrounding scene at all
  * -2  candidate appears only in the far background
A rule picks the argmax; ties or zero-evidence rows fall back to the base label.

Usage:
  python candidate_verify.py --volume 4 --start 90 --end 199 \
      --base-tag ab_g3_a --tag cv1 [--limit 20]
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
import prompts  # noqa: E402

WORK = ROOT / "work"

PROPOSE_SYSTEM = """你是小说对话标注的复核员。你只输出候选，不做最终决定，不解释。"""

PROPOSE_RULES = """读场景原文，为每一句带 [D编号] 的引语列出**说话人候选**。

要求：
1. 每句给出 2-3 个候选，按可能性从高到低排列；第一候选必须是你最相信的。
2. 候选只能来自「可用称呼」，或原文里明确出现的职业/身份泛称。
3. 每个候选给一个证据行号，该行必须真的支持这个候选（给不出就别列它）。
4. 如果这句**不是任何人当场说的**（拟声、被谈论的词、纯环境声），第一候选写 无人称引语。
5. 每句输出一行，格式：D编号|候选1:L行号|候选2:L行号|候选3:L行号
6. 不要输出表头、解释或空行。"""


def entity_block(registry: dict) -> str:
    rows = []
    for c in registry.get("characters", []):
        alias = "、".join(c.get("unique_aliases") or [])
        rows.append(f"- {c['canonical']}" + (f"（别名：{alias}）" if alias else ""))
    return "\n".join(rows)


def render(lines: list[str], recs: list[dict], lo: int, hi: int) -> tuple[str, list[int]]:
    ids = {r["d"]: r["line"] for r in recs}
    target = {d: ln for d, ln in ids.items() if lo <= ln <= hi}
    by_line: dict[int, list[int]] = {}
    for d, ln in target.items():
        by_line.setdefault(ln, []).append(d)
    out = []
    for ln in range(lo, hi + 1):
        text = lines[ln - 1]
        for d in by_line.get(ln, []):
            text = re.sub(r"「", f"「[D{d}]", text, count=1)
        out.append(f"L{ln}: {text}")
    return "\n".join(out), sorted(target)


def name_forms(canonical: str, registry: dict) -> list[str]:
    for c in registry.get("characters", []):
        if c["canonical"] == canonical:
            return [canonical] + list(c.get("unique_aliases") or [])
    return [canonical]


def score_candidates(cands: list[tuple[str, int | None]], quote_line: int,
                     lines: list[str], registry: dict) -> list[tuple[float, str, str]]:
    scored = []
    for canon, ev in cands:
        if canon == "无人称引语":
            scored.append((0.0, canon, "np"))
            continue
        forms = name_forms(canon, registry)
        near = any(f and f in lines[quote_line - 1] for f in forms)
        window = "\n".join(lines[max(0, quote_line - 3):quote_line + 2])
        near3 = any(f and f in window for f in forms)
        s = 0.0
        if near:
            s += 3
        elif near3:
            s += 2
        if ev and 1 <= ev <= len(lines):
            ev_text = lines[ev - 1]
            if any(f and f in ev_text for f in forms):
                s += 1.5
            if abs(ev - quote_line) <= 8:
                s += 0.5
        scored.append((s, canon, f"near={near} near3={near3} ev={ev}"))
    return scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--base-tag", required=True)
    ap.add_argument("--tag", default="cv1")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    lines = read_lines(ROOT / "data" / ("novel.txt" if args.volume == 1
                                       else f"volume{args.volume}/novel.txt"))
    recs = build_records(args.volume)
    registry = json.loads((WORK / f"vol{args.volume}" / "registry.json").read_text(encoding="utf-8"))

    base_path = ANN / "results" / f"baseline_vol{args.volume}_{args.base_tag}" / "raw_output.txt"
    base = {}
    for line in base_path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                base[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass

    quote_lines = [r["line"] for r in recs if args.start <= r["d"] <= args.end]
    quotes = [r for r in recs if args.start <= r["d"] <= args.end]
    if args.limit:
        quotes = quotes[:args.limit]
    step = args.window
    blocks = []
    for i in range(0, len(quotes), step):
        chunk = quotes[i:i + step]
        blocks.append(chunk)

    out_rows: dict[int, str] = {}
    log = []
    for chunk in blocks:
        lo = max(1, chunk[0]["line"] - 15)
        hi = min(len(lines), chunk[-1]["line"] + 15)
        text, d_ids = render(lines, recs, lo, hi)
        user = (f"【可用称呼】\n{entity_block(registry)}\n\n"
                f"【场景原文】\n{text}\n\n{PROPOSE_RULES}")
        content, usage = chat(args.model,
                              [{"role": "system", "content": PROPOSE_SYSTEM},
                               {"role": "user", "content": user}],
                              max_tokens=8000, temperature=0.0, timeout=900,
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
                if ":" in cell:
                    name, ev = cell.split(":", 1)
                elif "：" in cell:
                    name, ev = cell.split("：", 1)
                else:
                    name, ev = cell, ""
                ev = ev.strip().lstrip("L")
                cands.append((name.strip(), int(ev) if ev.isdigit() else None))
            parsed[d] = cands

        for r in chunk:
            d = r["d"]
            cands_in = parsed.get(d) or []
            canon_cands = []
            for name, ev in cands_in:
                canon = resolve_label(name, registry) or name
                canon_cands.append((canon, ev))
            if not canon_cands:
                out_rows[d] = base.get(d, "")
                log.append({"d": d, "chosen": out_rows[d], "rule": "no_candidates"})
                continue
            scored = score_candidates(canon_cands, r["line"], lines, registry)
            scored.sort(key=lambda x: -x[0])
            top = scored[0]
            runner = scored[1] if len(scored) > 1 else None
            if top[0] <= 0 or (runner and top[0] - runner[0] < 1.0):
                out_rows[d] = base.get(d, "")
                log.append({"d": d, "chosen": out_rows[d], "rule": "ambiguous",
                            "cands": [(c, s) for s, c, _ in scored]})
            else:
                out_rows[d] = top[1]
                log.append({"d": d, "chosen": top[1], "rule": "rule_pick",
                            "base": base.get(d, ""), "score": top[0],
                            "cands": [(c, s) for s, c, _ in scored]})

    out_dir = ANN / "results" / f"baseline_vol{args.volume}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = []
    for r in recs:
        lab = out_rows.get(r["d"]) or base.get(r["d"], "")
        merged.append(f"D{r['d']:04d}|{lab}")
    (out_dir / "raw_output.txt").write_text("\n".join(merged) + "\n", encoding="utf-8")
    (out_dir / "candidate_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = sum(1 for d, lab in out_rows.items() if lab != base.get(d))
    print(f"vol{args.volume} {args.tag}: {len(out_rows)} rows, changed={changed}, "
          f"blocks={len(blocks)}")


if __name__ == "__main__":
    main()
