# -*- coding: utf-8 -*-
"""Cast-relation graph built **only from narrative text** (no labels, no gold).

Motivation
----------
Speaker attribution is currently framed as "pick 1 of N characters" where N is
every character in the volume (14-22 in this corpus).  Most of those are simply
not present in the paragraph, so the real candidate set is 2-3.  If we can
recover "who is in this scene" from the narration alone, the task turns from
*detection* ("is this label wrong?") into *discrimination* ("which of these
three said it?").

Hard rule (see docs/reviews/角色关系图_原型与验证_2027-01-01.md)
--------------------------------------------------------------
This module must never read a labelling product:
  forbidden : work/volN/final_decisions.jsonl, decisions.jsonl, blind_*,
              audit_*, reverse_*, arbiter_*, *.checkpoint.json,
              data/volumeN/labeled*.txt, annotator/results/**
  allowed   : data/novel.txt  (the raw narration)
              work/volN/registry.json      -> character NAMES only
                                              (canonical / unique_aliases)
              work/volN/entities_*.json    -> generic_refs only
              work/volN/scenes.json        -> scene boundaries only

`registry.json` is derived from gold *labels*, so we only take the name lists
from it: "what names exist" is not the answer, "which line belongs to whom" is.
The dependency is declared as one of three `name_source` levels so the
evaluation can measure how much the numbers move between them:

  canonical : canonical names only                      (most conservative)
  registry  : canonical + unique_aliases                (default)
  full      : canonical + unique_aliases + generic_refs (most permissive)

Everything is deterministic regex work — no model calls.

Signals extracted
-----------------
S1 name_gap     : A QUOTE_RE span separates mention(A) from the speech verb and
                  mention(B) sits after the verb.  In Japanese/Chinese quoted
                  dialogue ("「…」X对Y说") the subject is the *nearest* mention
                  before the verb, so B is the speaker and A the addressee.
S2 left_name    : speaker was named at the end of the previous line.
                  "罗伦斯不禁发出声音说：" / "\\n「…」"
S3 body_cue     : a body-action cue for X in the run-up to the quote.
S4 pronoun      : a pronoun-only line using 他/她.  Not treated as a speaker;
                  recorded so the evaluator can show how much it would help.
S5 alternation  : in a run (consecutive quotes separated by <=2 narration
                  lines), if exactly two speakers were cued, the run is ABAB.

Public API
----------
build_relation_graph(volume, name_source="registry")  -> dict  (relations.json)
extract_cues(lines, alias_table)                       -> list[dict]
nearby_candidates(cues, recs)                          -> {d: set[str]}
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"

QUOTE_RE = re.compile(r"「([^」]*)」")
SENT_SPLIT = re.compile(r"(?<=[。！？!?…])")

# Speech verbs.  Ordered loosely by how strongly they imply "someone spoke".
SPEECH_VERB = (
    "说道|说|问道|问|答道|答|回道|回应|回答|嘀咕|喃喃|嘟囔|低语|喊道|喊|叫道|叫|"
    "怒吼|吼道|吼|骂道|骂|宣称|宣布|开口|插嘴|补充|接着说|继续说|应道|附和|"
    "叹息|叹了口气|苦笑|笑道|微笑|嘲讽|咕哝|悄声|小声说|大声说|自言自语"
)
_ADDRESS = r"(?:对|向|朝|冲着|跟|和|与)"
_ADDRESS_TAIL = r"(?:说|问|答|道|喊|叫|警告|解释|抗议|抱怨|指出|说明)"

# S1:  「引语」 A 对 B <verb>
GAP_ADDRESS_AFTER = re.compile(
    r"^\s*(?P<a>[\u4e00-\u9fff]{2,6}?)" + _ADDRESS + r"(?P<b>[\u4e00-\u9fff]{2,6}?)"
    + _ADDRESS_TAIL
)
# S1': 「引语」 A <verb>          (subject only)
GAP_SUBJECT_AFTER = re.compile(r"^\s*(?P<a>[\u4e00-\u9fff]{2,6}?)" + "(?:" + SPEECH_VERB + ")")
# S2:  <name> ... <verb>「           (speaker named at the tail of the previous line)
LEFT_TAIL_NAME = re.compile(
    r"(?P<name>[\u4e00-\u9fff]{2,6}?)(?:不禁|不由得|也|又|便|就|于是|于是乎|随即|随即又|只好|只能|只得)?"
    r"(?:[^「」]{0,18}?)" + "(?:" + SPEECH_VERB + r")[^「」]{0,8}[：:]?\s*$"
)
# 说话人：「引语」
SPEAKER_COLON = re.compile(r"^(?P<name>[\u4e00-\u9fff]{2,6})[：:]\s*「")
# 罗伦斯一边…一边「引语」  /  赫萝冷笑着说　「引语」
LEFT_INLINE_NAME = re.compile(
    r"(?P<name>[\u4e00-\u9fff]{2,6}?)(?:[^「」]{0,12}?)" + "(?:" + SPEECH_VERB + r")[^「」]{0,6}$"
)
PRONOUN_SUBJECT = re.compile(r"^\s*(?:他|她|它)(?:又|也|便|就)?(?:说|问|答|道|喊|叫|回答)")
BODY_CUE = re.compile(
    r"(?P<name>[\u4e00-\u9fff]{2,6}?)(?:[^「」]{0,6}?)"
    r"(?:叹了口气|叹口气|点头|摇头|皱眉|耸了耸肩|耸耸肩|苦笑着|苦笑|笑了笑|笑了|"
    r"沉默|眨眨眼|眨了眨眼|转过头|回头|低下头|抬起|握紧|放下|喝了|吃着|瞪着|凝视着)"
)
NULL_SPEAKER = {"无人称", "无人称引语", "非人物发声", "非人物"}
NARRATION = "旁白"

NAME_SOURCES = ("canonical", "registry", "full")


# ─────────────────────────── 名称表 ───────────────────────────


@dataclass
class AliasTable:
    """canonical -> surface forms, longest first (greedy matching)."""

    entries: dict[str, list[str]] = field(default_factory=dict)
    generic: dict[str, list[str]] = field(default_factory=dict)

    def all_forms(self) -> dict[str, str]:
        """surface form -> canonical, longest form wins on collision."""
        out: dict[str, str] = {}
        for canonical, forms in self.entries.items():
            for form in forms:
                if form and (form not in out or len(form) > len(out[form])):
                    out[form] = canonical
        return out

    @property
    def forms_sorted(self) -> list[str]:
        return sorted(self.all_forms(), key=len, reverse=True)

    def __len__(self) -> int:
        return len(self.entries)


def load_aliases(volume: int, name_source: str = "registry") -> AliasTable:
    """Build the alias table from the allowed name-only sources."""
    if name_source not in NAME_SOURCES:
        raise ValueError(f"name_source must be one of {NAME_SOURCES}")
    table = AliasTable()
    reg = json.loads((WORK / f"vol{volume}" / "registry.json").read_text(encoding="utf-8"))
    for ch in reg.get("characters", []):
        canonical = str(ch.get("canonical", "")).strip()
        if not canonical:
            continue
        forms = [canonical]
        if name_source in ("registry", "full"):
            forms += [str(a).strip() for a in ch.get("unique_aliases", []) if str(a).strip()]
        table.entries[canonical] = list(dict.fromkeys(forms))
    if name_source == "full":
        ent_dir = sorted((WORK / f"vol{volume}").glob("entities_*.json"))
        for path in ent_dir:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for ch in payload.get("characters", []):
                canonical = str(ch.get("canonical", "")).strip()
                if canonical not in table.entries:
                    continue
                refs = [str(g).strip() for g in ch.get("generic_refs", []) if str(g).strip()]
                table.generic[canonical] = list(dict.fromkeys(refs))
                table.entries[canonical] = list(
                    dict.fromkeys(table.entries[canonical] + refs)
                )
    return table


def scene_boundaries(lines: list[str], recs: list[dict], max_turns: int = 40) -> list[dict]:
    """Scene ranges from raw text only.

    Deliberately *not* ``work/volN/scenes.json``: that file is built by
    ``dataset.build_scenes`` which feeds the ``answers.txt`` quote list into
    ``build_scene_segments``.  The segmentation only looks at line content and
    dialogue count, but re-deriving it from ``novel.txt`` keeps this module
    clean of every labelling product.
    """
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.scene_sequence import build_scene_segments  # noqa: E402

    dialogue_list = [(r["line"], r["quote"]) for r in recs]
    segs = build_scene_segments(lines, dialogue_list, max_turns=max_turns)
    return [
        {
            "scene_id": s["scene_id"],
            "d_start": s["start_index"] + 1,
            "d_end": s["end_index"],
            "raw_start": s["raw_start"],
            "raw_end": s["raw_end"],
        }
        for s in segs
    ]


def quote_occurrences(lines: list[str]) -> list[dict]:
    """Reading-order quote index.  Text-only (the same regex as dataset.py)."""
    out: list[dict] = []
    for line_no, line in enumerate(lines, 1):
        ordinal = 0
        for match in QUOTE_RE.finditer(line):
            ordinal += 1
            out.append(
                {
                    "d": len(out) + 1,
                    "line": line_no,
                    "ord": ordinal,
                    "quote": match.group(0),
                    "text": match.group(1),
                    "start": match.start(),
                    "end": match.end(),
                }
            )
    return out


# ─────────────────────────── 线索抽取 ───────────────────────────


def _match_name(chunk: str, table: AliasTable) -> tuple[str, str] | None:
    """Return (canonical, surface) when *chunk* starts with a known name."""
    forms = table.all_forms()
    for form in sorted(forms, key=len, reverse=True):
        if chunk.startswith(form):
            return forms[form], form
    return None


def _resolve(token: str, table: AliasTable) -> tuple[str, str] | None:
    """Return (canonical, surface) if *token* is (a prefix/suffix of) a name."""
    forms = table.all_forms()
    if token in forms:
        return forms[token], token
    for form in sorted(forms, key=len, reverse=True):
        if token.endswith(form):
            return forms[form], form
        if token.startswith(form):
            return forms[form], form
    return None


def _cues_for_quote(
    rec: dict, lines: list[str], table: AliasTable
) -> list[dict]:
    """All narrative cues that point at who spoke the quote in *rec*."""
    cues: list[dict] = []
    line = lines[rec["line"] - 1]
    before = line[: rec["start"]]
    after = line[rec["end"]:]

    # 说话人：「引语」
    m = SPEAKER_COLON.match(line)
    if m:
        hit = _resolve(m.group("name"), table)
        if hit:
            cues.append({"d": rec["d"], "char": hit[0], "surface": hit[1], "signal": "speaker_colon", "w": 0.95})

    # 「引语」罗伦斯一边…  (same line, name before the verb)
    if before.strip():
        m = LEFT_INLINE_NAME.search(before.strip())
        if m:
            hit = _resolve(m.group("name"), table)
            if hit:
                cues.append({"d": rec["d"], "char": hit[0], "surface": hit[1], "signal": "left_inline", "w": 0.85})

    # 「引语」A 对 B 说   → A = addressee, B = speaker
    if after.strip():
        m = GAP_ADDRESS_AFTER.match(after)
        if m:
            first = _match_name(m.group("a"), table)
            second = _match_name(m.group("b"), table)
            if second:
                cues.append({"d": rec["d"], "char": second[0], "surface": second[1],
                             "signal": "gap_address_speaker", "w": 0.9})
            if first:
                cues.append({"d": rec["d"], "char": first[0], "surface": first[1],
                             "signal": "gap_address_addressee", "w": 0.5,
                             "role": "addressee"})
        else:
            m = GAP_SUBJECT_AFTER.match(after)
            if m:
                hit = _match_name(m.group("a"), table)
                if hit:
                    cues.append({"d": rec["d"], "char": hit[0], "surface": hit[1],
                                 "signal": "gap_subject", "w": 0.9})

    # 前一行末尾的名字 + 说话动词  ( "罗伦斯不禁发出声音说：" )
    prev_idx = rec["line"] - 2
    if prev_idx >= 0:
        prev = lines[prev_idx].strip()
        if prev and "「" not in prev:
            m = LEFT_TAIL_NAME.search(prev)
            if m:
                hit = _resolve(m.group("name"), table)
                if hit:
                    cues.append({"d": rec["d"], "char": hit[0], "surface": hit[1],
                                 "signal": "left_name", "w": 0.75})
            # 代词作主语：只记录，不当作说话人
            if PRONOUN_SUBJECT.match(prev):
                cues.append({"d": rec["d"], "char": "", "surface": prev[:1],
                             "signal": "pronoun_subject", "w": 0.0})

    # 行内出现过的所有名字（只用于场景参与者，不用于判说话人）
    return cues


def mention_spans(lines: list[str], table: AliasTable) -> dict[int, list[dict]]:
    """line -> [{char, surface, start, end, generic}]  (narrative mentions only)."""
    forms = table.all_forms()
    generic_forms = {
        g: c for c, forms_ in table.generic.items() for g in forms_
    }
    out: dict[int, list[dict]] = defaultdict(list)
    for line_no, line in enumerate(lines, 1):
        taken: list[tuple[int, int]] = []
        for form in sorted(set(forms) | set(generic_forms), key=len, reverse=True):
            canonical = forms.get(form) or generic_forms.get(form)
            start = 0
            while True:
                idx = line.find(form, start)
                if idx < 0:
                    break
                start = idx + 1
                if any(not (idx + len(form) <= s or idx >= e) for s, e in taken):
                    continue
                taken.append((idx, idx + len(form)))
                out[line_no].append(
                    {
                        "char": canonical,
                        "surface": form,
                        "start": idx,
                        "end": idx + len(form),
                        "generic": form in generic_forms and form not in forms,
                    }
                )
    return out


def body_cues(lines: list[str], table: AliasTable) -> dict[int, list[dict]]:
    """line -> [{char, surface, cue}] for body-action cues."""
    out: dict[int, list[dict]] = defaultdict(list)
    for line_no, line in enumerate(lines, 1):
        if "「" in line:
            continue
        for m in BODY_CUE.finditer(line):
            hit = _resolve(m.group("name"), table)
            if hit:
                out[line_no].append({"char": hit[0], "surface": hit[1],
                                     "cue": m.group(0)[len(m.group("name")):][:12]})
    return out


# ─────────────────────────── 近邻候选 ───────────────────────────


@dataclass
class Window:
    """Narration context of one quote: which characters are around it."""

    before: list[str] = field(default_factory=list)   # nearest first
    after: list[str] = field(default_factory=list)


def nearby_candidates(
    recs: list[dict],
    lines: list[str],
    mentions: dict[int, list[dict]],
    bodies: dict[int, list[dict]],
    *,
    before_lines: int = 3,
    after_lines: int = 2,
    include_body: bool = True,
) -> dict[int, Window]:
    """For each quote, collect the characters mentioned in a ±k line window.

    Split into `before` (narration leading into the quote — carries the queue)
    and `after` (narration following it — usually the consequence, weaker).
    """
    out: dict[int, Window] = {}
    live_lines = sorted({r["line"] for r in recs})
    for rec in recs:
        ln = rec["line"]
        win = Window()
        for step in range(1, before_lines + 1):
            probe = ln - step
            if probe <= 0:
                break
            if any(probe == other for other in live_lines) and step > 1:
                break  # another quote line interrupts the context
            names = [m["char"] for m in mentions.get(probe, [])]
            if include_body:
                names += [b["char"] for b in bodies.get(probe, [])]
            for name in names:
                if name not in win.before:
                    win.before.append(name)
        for step in range(1, after_lines + 1):
            probe = ln + step
            if probe > len(lines):
                break
            if any(probe == other for other in live_lines) and step > 1:
                break
            names = [m["char"] for m in mentions.get(probe, [])]
            if include_body:
                names += [b["char"] for b in bodies.get(probe, [])]
            for name in names:
                if name not in win.after:
                    win.after.append(name)
        out[rec["d"]] = win
    return out


def ordered_candidates(window: Window, limit: int | None = None) -> list[str]:
    """Recency-ordered, de-duplicated candidate list (before first, then after)."""
    seen: list[str] = []
    for name in window.before + window.after:
        if name not in seen:
            seen.append(name)
    return seen[:limit] if limit else seen


# ─────────────────────────── 关系图 ───────────────────────────


def build_relation_graph(
    volume: int,
    *,
    name_source: str = "registry",
    before_lines: int = 3,
    after_lines: int = 2,
) -> dict:
    """Build relations.json for one volume from narration only."""

    def _volume_path(name: str) -> Path:
        return ROOT / "data" / ("novel.txt" if volume == 1 else f"volume{volume}/novel.txt")

    lines = _volume_path("novel").read_text(encoding="utf-8-sig").splitlines()
    table = load_aliases(volume, name_source)
    recs = quote_occurrences(lines)
    scenes = scene_boundaries(lines, recs)
    mentions = mention_spans(lines, table)
    bodies = body_cues(lines, table)
    cues = [c for rec in recs for c in _cues_for_quote(rec, lines, table)]

    # scene -> d range
    def scene_of_d(d: int) -> int:
        for idx, s in enumerate(scenes):
            if s["d_start"] <= d <= s["d_end"]:
                return idx
        return -1

    scene_participants: list[dict] = []
    for idx, scene in enumerate(scenes):
        counts: Counter[str] = Counter()
        for probe in range(scene["raw_start"], min(scene["raw_end"] + 1, len(lines) + 1)):
            for m in mentions.get(probe, []):
                counts[m["char"]] += 1
            for b in bodies.get(probe, []):
                counts[b["char"]] += 1
        for rec in recs:
            if scene["d_start"] <= rec["d"] <= scene["d_end"]:
                for cue in cues:
                    if cue["d"] == rec["d"] and cue["char"] and cue.get("role") != "addressee":
                        counts[cue["char"]] += 2
        scene_participants.append(
            {
                "scene_index": idx,
                "scene_id": scene["scene_id"],
                "d_start": scene["d_start"],
                "d_end": scene["d_end"],
                "raw_start": scene["raw_start"],
                "raw_end": scene["raw_end"],
                "participants": [n for n, _ in counts.most_common()],
                "mention_counts": dict(counts),
            }
        )

    # character -> {partner: weight}
    # weight factors: same-scene co-presence (normalised), addressee edges, alternation
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    for scene in scene_participants:
        people = [p for p in scene["participants"] if p]
        for a in people:
            for b in people:
                if a != b:
                    cooccur[a][b] += 1

    # addressee edges carry the strongest relation
    edges: dict[str, Counter[str]] = defaultdict(Counter)
    for cue in cues:
        if cue.get("role") == "addressee":
            speaker = next(
                (c for c in cues if c["d"] == cue["d"] and c.get("signal") == "gap_address_speaker"),
                None,
            )
            if speaker and speaker["char"] != cue["char"]:
                edges[speaker["char"]][cue["char"]] += 3

    # alternation: runs where exactly two speakers were cued
    runs = _build_runs(lines, recs)
    cue_by_d = defaultdict(list)
    for cue in cues:
        if cue["char"] and cue.get("role") != "addressee":
            cue_by_d[cue["d"]].append(cue)
    alt_counter: Counter[tuple[str, str]] = Counter()
    for run in runs:
        speakers = [cue_by_d[d][0]["char"] for d in run if cue_by_d.get(d)]
        distinct = list(dict.fromkeys(speakers))
        if len(distinct) == 2:
            alt_counter[tuple(sorted(distinct))] += 1

    relations: dict[str, dict[str, float]] = {}
    for a, partners in cooccur.items():
        total = sum(partners.values()) or 1
        row: dict[str, float] = {}
        for b, n in partners.items():
            score = n / total
            score += 0.5 * (edges[a][b] / max(1, sum(edges[a].values())))
            row[b] = round(score, 4)
        relations[a] = dict(sorted(row.items(), key=lambda kv: -kv[1]))

    alternation = [
        {"pair": list(pair), "runs": n} for pair, n in alt_counter.most_common()
    ]

    return {
        "volume": volume,
        "name_source": name_source,
        "characters": sorted(table.entries),
        "scenes": scene_participants,
        "relations": relations,
        "addressee_edges": {a: dict(c) for a, c in edges.items() if c},
        "alternation_pairs": alternation,
        "cue_stats": dict(Counter(c["signal"] for c in cues)),
        "cues": cues,
        "window": {"before_lines": before_lines, "after_lines": after_lines},
        "n_quotes": len(recs),
    }


def _build_runs(lines: list[str], recs: list[dict], max_narration: int = 2) -> list[list[int]]:
    """Consecutive quotes separated by at most `max_narration` narration lines."""
    runs: list[list[int]] = []
    cur: list[int] = []
    prev_line = None
    for rec in recs:
        ln = rec["line"]
        if cur and prev_line is not None and ln != prev_line:
            narration = sum(1 for k in range(prev_line + 1, ln) if "「" not in lines[k - 1])
            if narration > max_narration:
                runs.append(cur)
                cur = []
        cur.append(rec["d"])
        prev_line = ln if prev_line is None else max(prev_line, ln)
    if cur:
        runs.append(cur)
    return runs


__all__ = [
    "AliasTable",
    "NAME_SOURCES",
    "Window",
    "build_relation_graph",
    "body_cues",
    "load_aliases",
    "mention_spans",
    "nearby_candidates",
    "ordered_candidates",
    "quote_occurrences",
    "scene_boundaries",
]
