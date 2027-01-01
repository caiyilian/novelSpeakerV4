"""标注内联渲染器：把「说话人」直接写进小说文本，供"边标边看"的多轮标注使用。

设计对应 docs/方案_内联标注三轮审查_2027-01-01.md：

    「这是最后一件了吧？」<村民>

- 内联后全文只增加约 10% 字符（实测：卷2 从 143K → 156K 字符，≈78K token），
  1M 上下文完全装得下，符合 TPM 富余 / RPM 紧张的用法。
- 读回时用正则解析，缺失的引语自动补 `<???>`，便于发现漏标。

CLI:
    python inline_labels.py --volume 2 --labels work/vol2/final_decisions.jsonl \
        --out work/inline/vol2_baseline.txt
    python inline_labels.py --volume 2 --parse work/inline/vol2_baseline.txt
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
from dataset import ROOT as D, build_records, read_lines  # noqa: E402

WORK = D / "work"
QRE = re.compile(r"「([^」]{0,400})」")
MRE = re.compile(r"「([^」]{0,400})」<D(\d+)\|([^>]{1,24})>")


def labels_from_final(vol: int) -> dict[int, str]:
    out = {}
    for line in (WORK / f"vol{vol}" / "final_decisions.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["d"]] = r["final"]
    return out


def labels_from_raw(vol: int, tag: str) -> dict[int, str]:
    out = {}
    path = ANN / "results" / f"baseline_vol{vol}_{tag}" / "raw_output.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                out[int(a.lstrip("D"))] = b.strip()
            except ValueError:
                pass
    return out


def render(vol: int, labels: dict[int, str], missing: str = "???") -> str:
    lines = read_lines(D / "data" / ("novel.txt" if vol == 1 else f"volume{vol}/novel.txt"))
    recs = build_records(vol)
    by_line: dict[int, list[int]] = {}
    for r in recs:
        by_line.setdefault(r["line"], []).append(r["d"])
    out = []
    for ln, text in enumerate(lines, 1):
        ids = by_line.get(ln, [])
        if ids:
            it = iter(ids)

            def repl(m, it=it):
                d = next(it, None)
                if d is None:
                    return m.group(0)
                lab = labels.get(d) or missing
                return f"{m.group(0)}<D{d}|{lab}>"

            text = QRE.sub(repl, text)
        out.append(text)
    return "\n".join(out) + "\n"


def parse(text: str) -> list[dict]:
    """把内联文本读回成 [(行号, 引语, 标签)]，顺序与答案文件对齐。"""
    rows = []
    for ln, line in enumerate(text.splitlines(), 1):
        for m in MRE.finditer(line):
            rows.append({"line": ln, "d": int(m.group(2)), "quote": f"「{m.group(1)}」", "label": m.group(3)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    ap.add_argument("--labels", type=pathlib.Path)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--parse", type=pathlib.Path)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    if args.parse:
        text = args.parse.read_text(encoding="utf-8")
        rows = parse(text)
        recs = build_records(args.volume)
        print(f"{args.parse.name}: 解析出 {len(rows)} 条，应为 {len(recs)} 条")
        miss = [r for r in rows if r["label"].startswith("???")]
        print(f"  未标注行 {len(miss)}")
        for r in miss[:10]:
            print(f"    L{r['line']} {r['quote'][:40]}")
        return

    if args.labels:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        labels = {int(k): v for k, v in labels.items()} if isinstance(labels, dict) else {}
    else:
        labels = labels_from_final(args.volume)
    text = render(args.volume, labels)
    out = args.out or (WORK / "inline" / f"vol{args.volume}_{args.tag}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    chars = len(text)
    print(f"vol{args.volume}: {len(labels)} 条标签 → {out}")
    print(f"  字符 {chars} ≈ {chars//2} token")
    if args.stats:
        rows = parse(text)
        print(f"  回读 {len(rows)} 条（应为 {len(build_records(args.volume))} 条）")


if __name__ == "__main__":
    main()
