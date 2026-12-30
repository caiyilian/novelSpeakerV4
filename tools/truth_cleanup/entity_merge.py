"""Merge entity tables from two models into one registry with review flags."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from dataset import ROOT

WORK = ROOT / "work"
SEP_RE = re.compile(r"[·•‧・]")
GENERIC_HINTS = {
    "商人", "老板", "店员", "村民", "农夫", "骑士", "手下", "男子", "女子",
    "女孩", "少年", "青年", "老人", "老头", "大汉", "马夫", "鉴定员", "领主",
    "追兵", "众人", "人们", "店员", "女店员", "员工", "成员", "店员",
}


def norm(s: str) -> str:
    return SEP_RE.sub("", s.strip())


def is_generic(s: str, generic_refs: set[str]) -> bool:
    return s in generic_refs or any(g in s for g in GENERIC_HINTS)


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def load(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in data.get("characters", []):
        c = dict(c)
        c["_model"] = data.get("_meta", {}).get("model", path.stem)
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, required=True)
    args = ap.parse_args()

    files = sorted((WORK / f"vol{args.volume}").glob("entities_*.json"))
    files = [f for f in files if "_merged" not in f.name]
    if not files:
        raise SystemExit("no entity files")
    entities = []
    for f in files:
        entities.extend(load(f))

    generic_all = set()
    for c in entities:
        generic_all.update(c.get("generic_refs") or [])

    dsu = DSU(len(entities))
    for i, a in enumerate(entities):
        for j in range(i + 1, len(entities)):
            b = entities[j]
            ca, cb = norm(a.get("canonical", "")), norm(b.get("canonical", ""))
            ua = {norm(x) for x in (a.get("unique_aliases") or [])}
            ub = {norm(x) for x in (b.get("unique_aliases") or [])}
            if ca and ca == cb:
                dsu.union(i, j); continue
            if ca and ca in ub and not is_generic(ca, generic_all):
                dsu.union(i, j); continue
            if cb and cb in ua and not is_generic(cb, generic_all):
                dsu.union(i, j); continue
            shared = (ua & ub) - {norm(x) for x in generic_all}
            if shared:
                dsu.union(i, j)

    groups: dict[int, list[dict]] = {}
    for i, c in enumerate(entities):
        groups.setdefault(dsu.find(i), []).append(c)

    novel = "\n".join(
        (ROOT / "data" / "novel.txt").read_text(encoding="utf-8").splitlines()
        if args.volume == 1 else
        (ROOT / f"data/volume{args.volume}/novel.txt").read_text(encoding="utf-8").splitlines()
    )

    merged = []
    for k, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0].get("first_line", 0)), 1):
        canon_votes = Counter(norm(m.get("canonical", "")) for m in members)
        raw_canon = Counter(m.get("canonical", "") for m in members)
        aliases: set[str] = set()
        generics: set[str] = set()
        for m in members:
            aliases.update(m.get("unique_aliases") or [])
            generics.update(m.get("generic_refs") or [])

        candidates = list(raw_canon) + [a for a in aliases if not is_generic(a, generics)]
        scored = []
        for cand in candidates:
            if not cand:
                continue
            votes = canon_votes.get(norm(cand), 0)
            count = novel.count(cand)
            score = votes * 1000 + count
            if is_generic(cand, generics):
                score -= 5000
            if SEP_RE.search(cand):
                score -= 200
            scored.append((score, count, votes, cand))
        scored.sort(reverse=True)
        best = scored[0][3] if scored else members[0].get("canonical", "")
        aliases.discard(best)
        generics.discard(best)

        review = []
        if len(raw_canon) > 1 and not all(norm(x) in {norm(best), norm(best)} for x in raw_canon):
            review.append("canonical_conflict")
        if any(is_generic(a, generics) for a in aliases):
            review.append("generic_in_aliases")
        if len(members) > 1 and {m["_model"] for m in members} == {"sensenova-6.9-flash", "deepseek-flash"}:
            pass

        merged.append({
            "id": f"C{k:02d}",
            "canonical": best,
            "unique_aliases": sorted(aliases),
            "generic_refs": sorted(generics),
            "kind": "group" if any(m.get("kind") == "group" for m in members) else "person",
            "first_line": min(int(m.get("first_line") or 0) for m in members if m.get("first_line")) if any(m.get("first_line") for m in members) else 0,
            "evidence_line": max(int(m.get("evidence_line") or 0) for m in members),
            "note": " / ".join(filter(None, [m.get("note", "") for m in members])),
            "count": novel.count(best),
            "sources": sorted({m["_model"] for m in members}),
            "votes": [f"{m.get('canonical')}×{m['_model'][:10]}" for m in members],
            "review": review,
            "_score_top3": [(c, n, v) for _, n, v, c in scored[:3]],
        })

    out = {"characters": merged, "_meta": {"volume": args.volume, "source_files": [f.name for f in files]}}
    path = WORK / f"vol{args.volume}" / "entities_merged.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"vol{args.volume}: {len(entities)} raw -> {len(merged)} entities")
    for c in merged:
        flag = "!" if c["review"] or len(c["sources"]) == 1 else " "
        print(f" {flag}{c['id']} {c['canonical']:<14} x{c['count']:<4} "
              f"aliases={c['unique_aliases'][:4]} src={len(c['sources'])}")


if __name__ == "__main__":
    main()
