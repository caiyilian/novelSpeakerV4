import sys, json, pathlib, collections
ROOT = pathlib.Path("E:/projects/novelSpeakerV4")
sys.path.insert(0, str(ROOT / "annotator"))
sys.path.insert(0, str(ROOT / "tools" / "truth_cleanup"))
from sens_client import parse_pipe_lines
from labels import resolve_label

W = ROOT / "work"
O = W / "inline"
reg = json.loads((W / "vol5/registry.json").read_text(encoding="utf-8"))
gold = {r["d"]: r["final"] for r in map(json.loads, (W / "vol5/final_decisions.jsonl").read_text(encoding="utf-8").splitlines())}
start = {}
for line in (ROOT / "annotator/results/baseline_vol5_final/raw_output.txt").read_text(encoding="utf-8").splitlines():
    if "|" in line:
        a, b = line.split("|", 1)
        start[int(a.lstrip("D").lstrip("0") or "0")] = b.strip()

cm = lambda x: resolve_label(x, reg) or x
for tag in ["e2b"]:
    for r in (1,):
        a = dict(start)
        out = []
        for p in parse_pipe_lines((O / f"vol5_fix{r}_A.txt").read_text(encoding="utf-8"), min_fields=2):
            if p[0].upper().startswith("D"):
                try:
                    d = int(p[0][1:])
                except ValueError:
                    continue
                if d in a and p[1].strip():
                    a[d] = p[1].strip()
                    out.append((d, p[1].strip()))
        # A 输出了哪些非标准标签
        from eval_cli import NON_PERSON
        normal = {"罗伦斯", "赫萝", "伊弗", "无人称引语"}
        variants = collections.Counter(x for d, x in out if resolve_label(x, reg) is not None and x != (resolve_label(x, reg)))
        print("A 输出中可通过归一但不等价的变体:")
        for k, v in variants.most_common(20):
            print(f"   {k!r} x{v}  → 归一为 {resolve_label(k, reg)!r}")
        # 严格 vs 归属
        strict = sum(1 for d, g in gold.items() if a.get(d) == g)
        attr = sum(1 for d, g in gold.items() if a.get(d) and cm(a[d]) == cm(g))
        print(f"vol5 A后: 严格 {strict}/{len(gold)}={100*strict/len(gold):.2f}%  归属 {attr}/{len(gold)}={100*attr/len(gold):.2f}%")
