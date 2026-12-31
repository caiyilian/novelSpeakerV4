"""Stage 10: rescore every saved scheme against answers_v2 (no re-annotation)."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from dataset import ROOT
from labels import SPECIAL, resolve_label

WORK = ROOT / "work"
RESULTS = ROOT / "annotator" / "results"
D_RE = re.compile(r"D(\d+)\s*\|?\s*(.*)")

SCHEMES = {
    "cont基线": "",
    "整卷通道": "_evledger",
    "场景块": "_scene",
    "分歧仲裁": "_arb",
    "三通道仲裁": "_arb3",
    "对抗裁决": "_ref",
    "精确契约": "_arb5",
    "判据修正": "_npfix",
    "综合两层仲裁": "_final",
}


def read_pred(path: Path) -> dict[int, str]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = D_RE.match(line)
        if not m:
            continue
        d = int(m.group(1))
        rest = m.group(2).strip()
        if "|" in rest:
            rest = rest.split("|")[0].strip()
        if rest:
            out[d] = rest
    return out


def read_v2(volume: int) -> list[str]:
    txt = (WORK / "answers_v2" / f"volume{volume}_answers.txt").read_text(encoding="utf-8")
    return [m.group(1).strip() for m in re.finditer(r"【([^】]+)】", txt)]


def canon(label: str, registry: dict) -> str:
    if label in SPECIAL:
        return "无人称引语"
    r = resolve_label(label, registry)
    return r or label


def norm_output(label: str, volume: int) -> str:
    """Apply the production normalizer (annotator/normalize_labels.py)."""
    from normalize_labels_proxy import resolve_label_for
    return resolve_label_for(label, volume)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "rescore"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def equiv_for(volume: int) -> dict:
        p = Path(__file__).resolve().parent / "overrides" / f"equiv_vol{volume}.json"
        if not p.exists():
            return {}
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: v for k, v in d.items() if not k.startswith("_")}

    scores, details = [], {}
    for name, suffix in SCHEMES.items():
        row = {"scheme": name}
        for v in range(1, 6):
            folder = RESULTS / (f"baseline_vol{v}" if not suffix else f"baseline_vol{v}{suffix}")
            raw = folder / "raw_output.txt"
            gold_path = WORK / "answers_v2" / f"volume{v}_answers.txt"
            if not raw.exists() or not gold_path.exists():
                row[f"v{v}"] = None
                continue
            pred = read_pred(raw)
            pred_n = {d: norm_output(lab, v) for d, lab in pred.items()}
            gold = read_v2(v)
            equiv = equiv_for(v)
            reg = json.loads((WORK / f"vol{v}" / "registry.json").read_text(encoding="utf-8"))
            n = min(len(gold), max(pred) if pred else 0)
            strict = attr = norm_hit = 0
            wrong = []
            for d in range(1, len(gold) + 1):
                p = pred.get(d)
                g = gold[d - 1]
                if p is None:
                    wrong.append({"d": d, "pred": None, "gold": g})
                    continue
                if p == g:
                    strict += 1
                    norm_hit += 1
                elif pred_n.get(d) == g:
                    norm_hit += 1
                elif canon(p, reg) == canon(g, reg):
                    attr += 1
                elif canon(g, reg) in equiv.get(p, []):
                    attr += 1
                else:
                    wrong.append({"d": d, "pred": p, "gold": g})
            total = len(gold)
            row[f"v{v}"] = {
                "total": total,
                "strict": round(100 * strict / total, 2),
                "attribution": round(100 * (strict + attr) / total, 2),
                "normalized": round(100 * norm_hit / total, 2),
                "wrong": len(wrong),
            }
            details.setdefault(name, {})[v] = wrong[:200]
        vals = [row.get(f"v{v}") for v in range(1, 6)]
        if all(vals):
            row["avg_strict"] = round(sum(x["strict"] for x in vals) / 5, 2)
            row["avg_attribution"] = round(sum(x["attribution"] for x in vals) / 5, 2)
            row["avg_normalized"] = round(sum(x["normalized"] for x in vals) / 5, 2)
        scores.append(row)

    (out / "scores.json").write_text(
        json.dumps({"scores": scores, "errors_sample": details}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    lines = ["| 方案 | 口径 | " + " | ".join(f"卷{v}" for v in range(1, 6)) + " | 平均 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in scores:
        for key, label_txt in (("strict", "严格"), ("attribution", "归属"), ("normalized", "归一后")):
            cells = []
            for v in range(1, 6):
                x = r.get(f"v{v}")
                cells.append("—" if not x else f"{x[key]:.2f}")
            avg = r.get({"strict": "avg_strict", "attribution": "avg_attribution",
                         "normalized": "avg_normalized"}[key], "—")
            lines.append(f"| {r['scheme']} | {label_txt} | " + " | ".join(cells) + f" | {avg} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
