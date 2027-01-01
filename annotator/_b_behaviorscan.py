"""查 B/C 的 completion_tokens 与 chars 的比例：识别"推理消耗型"调用。

若 completion_tokens 远大于 chars/0.64，说明 token 花在了不落盘的思考里。
"""
import json, pathlib

ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
LOG = ROOT / "work" / "_usage.jsonl"
rows = []
for line in LOG.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    tag = str(r.get("tag", ""))
    if ("-B" in tag or "-C" in tag) and "e2" not in tag:
        rows.append(r)

print(f"历史 B/C 调用 {len(rows)} 条")
print(f"{'tag':<26}{'model':<24}{'prompt':>8}{'comp':>8}{'chars':>7}{'comp/char':>10}{'推断':>8}")
rows.sort(key=lambda r: -(r.get("completion_tokens") or 0))
ratio_hi = []
for r in rows:
    ct = r.get("completion_tokens") or 0
    ch = r.get("chars") or 0
    ratio = ct / max(ch, 1)
    flag = ""
    if ch < 5000 and ct > 3000:
        flag = "推理型"
        ratio_hi.append(r)
    print(f"{r.get('tag',''):<26}{str(r.get('model',''))[:23]:<24}{r.get('prompt_tokens') or 0:>8}"
          f"{ct:>8}{ch:>7}{ratio:>10.2f}{flag:>8}")
print(f"\n推理型（chars<5000 但 comp>3000）共 {len(ratio_hi)} 条")
for r in ratio_hi:
    print(f"  {r['tag']}: comp={r['completion_tokens']} chars={r['chars']} model={r['model']}")
