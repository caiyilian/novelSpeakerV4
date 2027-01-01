# -*- coding: utf-8 -*-
"""Cast-relation graph built **only from narrative text** (no labels, no gold).

Motivation
----------
Speaker attribution is currently framed as "pick 1 of N characters" where N is
every character in the volume (14-22 in this corpus).  Most of those are not in
the paragraph at all, so the real candidate set is 2-3.  If "who is in this
scene" can be recovered from the narration alone, the task turns from
*detection* ("is this label wrong?") to *discrimination* ("which of these three
said it?").

Hard rule (see docs/reviews/角色关系图_原型与验证_2027-01-01.md)
--------------------------------------------------------------
This module must never read a labelling product.  Forbidden:
  work/volN/final_decisions.jsonl, decisions.jsonl, blind_*, audit_*,
  reverse_*, arbiter_*, data/volumeN/labeled*.txt, data/volumeN/answers*.txt,
  annotator/results/**
Allowed:
  data/novel.txt                     raw narration
  work/volN/registry.json           name lists only (canonical/unique_aliases)
  work/volN/entities_*.json         generic_refs only

`registry.json` is derived from gold labels, so only the **name list** is taken
from it — "what names exist" is not the answer, "which quote belongs to whom" is.
Three dependency levels are exposed so the evaluation can quantify the risk:

  canonical : canonical names only                      (most conservative)
  registry  : canonical + unique_aliases                (default)
  full      : canonical + unique_aliases + generic_refs (most permissive)

What the narration actually provides (measured on vol1)
------------------------------------------------------
  quote_prev_verb     366   「…」 / next-line "X ... 说道。"   (346 carry a name)
  quote_next_verb     312   "X ... 说：\\n「…」"               (298 carry a name)
  quote_bare          597   「…」 with no verb sentence adjacent
So most explicit speaker hints sit on the line **after** the quote, because the
paragraph that follows usually opens with the speaker.  `x_after` handles that;
`_queue` handles the bare case via the ABAB exchange prior.

Pipeline
--------
1. `prose_units`   — narrative blocks (paragraphs joining across line breaks)
2. `find_mentions` — greedy longest-match name lookup inside prose units
3. `attribute_prose` —"说「」" inside prose, then "X ... 说道" verb proximity
4. `base_labels`   — quote-level cues (tail / prev / next / left-clause)
5. `queue_pass`    — ABAB alternation inside a run, phases from direct cues
6. `scene_participants` / `relations` — graph products

Every label produced here carries a `source` and a `confidence`; downstream
consumers may treat `source in {"prose_speech", "prev", "next", ...}` as
"explicitly stated by the narration".

Public API
----------
build(volume, name_source="registry") -> Graph
Graph.labels        dict[int, Label]   d -> attribution
Graph.scenes        list[dict]         scene ranges + participant priors
Graph.relations     dict[str, dict[str, float]]
Graph.to_relations_json()              serialisable summary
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
FULL_QUOTE_LINE = re.compile(r"^\s*((?:「[^」]*」\s*)+)$")
SENT_END = "。！？!?…\n"

SPEECH_VERB = (
    "说道|说|问道|问|答道|答|回道|回答|回应|应道|嘀咕|喃喃|嘟囔|低语|喊道|喊|叫道|叫|"
    "怒吼|吼道|吼|骂道|骂|宣称|宣布|开口|插嘴|补充|继续说|接着说|附和|叹息|叹了口气|"
    "苦笑|笑道|嘲讽|咕哝|悄声|自言自语|念着|念道|说着|回答着|抗议|抱怨|指出|警告|"
    "这么说道|如此说道|这么说|如此说|这么喊|如此喊|说道"
)
_VERB = "(?:" + SPEECH_VERB + ")"
_ADDRESS = r"(?:对|向|朝|冲着|跟|和|与)"
_ADDRESS_TAIL = r"(?:说|问|答|道|喊|叫|警告|解释|抗议|抱怨|指出|说明)"

ADDRESS_AFTER = re.compile(
    r"^\s*(?P<a>[\u4e00-\u9fff]{2,6}?)" + _ADDRESS + r"(?P<b>[\u4e00-\u9fff]{2,6}?)" + _ADDRESS_TAIL
)
SPEECH_BEFORE = re.compile(r"(?P<chunk>[^「」]{0,4}?)[：:]?\s*「")
SPEAKER_COLON = re.compile(r"^(?P<name>[\u4e00-\u9fff]{2,6})[：:]\s*「")
ATTR_SENT = re.compile(
    r"(?P<chunk>[^。！？!?…\n]{0,42}?)(?P<verb>" + SPEECH_VERB + r")"
)
PRONOUN_SUBJECT = re.compile(r"^\s*(?:他|她|它)(?:又|也|便|就)?(?:说|问|答|道|喊|叫|回答)")
BODY_CUE = re.compile(
    r"(?P<name>[\u4e00-\u9fff]{2,6}?)(?:[^「」。！？]{0,6}?)"
    r"(?:叹了口气|叹口气|点头|摇头|皱眉|耸了耸肩|耸耸肩|苦笑着|苦笑|笑了笑|笑了|"
    r"沉默|眨眨眼|眨了眨眼|转过头|回头|低下头|抬起|握紧|放下|喝了|吃着|瞪着|凝视着|"
    r"皱起|皱紧|笑了|微笑着|冷笑着)"
)
SENTENCE_SHAPE = re.compile(r"的[^。！？]{0,6}$")

NULL_SPEAKER = {"无人称", "无人称引语", "非人物发声", "非人物"}
NARRATION = "旁白"
NAME_SOURCES = ("canonical", "registry", "full")

# pronouns / deictics that may legitimately end a speaker clause; long-match
# names ending in these are ambiguous ("年轻骑士" vs "骑士") and are penalised.
WEAK_SUFFIX = set("他她它我你汝咱俺您谁这那")

STOP_CLAUSE = set("谁这那此该各某每")
CLAUSE_ACCEPT_SHAPE = re.compile(
    r"(?:骑士|女子?|男子?|少女|少年|老人|老翁|旅人|行人|男人|女人|大汉|众人|人们|"
    r"商人|农夫|村民|民众|人们|手下|卫兵?|兵士|士兵|士兵|老板|店主|仆人|侍从|"
    r"大叔|大爷|大妈|孩子|小孩|家伙|青年|年轻人|中年人|声音|回答|发问)"
)
# body / appearance cues that describe a *person* without using a name
DESCRIPTOR_CUE = re.compile(
    r"(?:少女|女子|女孩|男子|年轻人|青年|老人|老翁|少年|大汉|众人|人们|人群|"
    r"骑士|卫兵|士兵|农夫|村民|商人|店主|老板|店员|仆人|侍从|旅人)"
)


@dataclass
class Label:
    d: int
    line: int
    quote: str
    speaker: str
    source: str          # prose_speech / tail / prev / next / left / queue / none
    confidence: float
    evidence_line: int = 0
    note: str = ""

    @property
    def direct(self) -> bool:
        return self.source in DIRECT_SOURCES

    def as_dict(self) -> dict:
        return {
            "d": self.d,
            "line": self.line,
            "quote": self.quote,
            "speaker": self.speaker,
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "evidence_line": self.evidence_line,
            "note": self.note,
        }


DIRECT_SOURCES = {"prose_speech", "tail", "prev", "next", "left", "colon"}


# ─────────────────────────── names ───────────────────────────


@dataclass
class AliasTable:
    entries: dict[str, list[str]] = field(default_factory=dict)
    generic: dict[str, list[str]] = field(default_factory=dict)
    # surface -> candidates, including ambiguous short substrings
    _index: dict[str, list[str]] = field(default_factory=dict)

    def all_forms(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for canonical, forms in self.entries.items():
            for form in forms:
                if form and (form not in out or len(form) > len(out[form])):
                    out[form] = canonical
        return out

    def forms_sorted(self) -> list[str]:
        return sorted(self.all_forms(), key=len, reverse=True)

    def find(self, text: str, start: int = 0) -> list[tuple[int, int, str, str]]:
        """Greedy longest-match over *all* surface forms.  No overlap allowed."""
        forms = self.forms_sorted()
        table = self.all_forms()
        hits: list[tuple[int, int, str, str]] = []
        pos = start
        while pos < len(text):
            best = None
            for form in forms:
                if text.startswith(form, pos):
                    best = form
                    break
            if best is None:
                pos += 1
                continue
            hits.append((pos, pos + len(best), table[best], best))
            pos += len(best)
        return hits


def load_aliases(volume: int, name_source: str = "registry") -> AliasTable:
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
        for path in sorted((WORK / f"vol{volume}").glob("entities_*.json")):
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
                table.entries[canonical] = list(dict.fromkeys(table.entries[canonical] + refs))
    return table


def _longest_suffix_name(chunk: str, table: AliasTable) -> tuple[str, str] | None:
    """Longest surface form that is a suffix of *chunk* (greedy, no scoring)."""
    best: tuple[str, str] | None = None
    table_forms = table.all_forms()
    for form in sorted(table_forms, key=len, reverse=True):
        if chunk.endswith(form):
            best = (table_forms[form], form)
            break
    return best


def resolve_speaker_chunk(
    chunk: str, table: AliasTable, *, allow_surface: bool = True
) -> tuple[str, str, float] | None:
    """Pick the speaker from a narration clause such as '罗伦斯苦笑着'.

    Returns (label, source_surface, confidence) or None.

    Scoring (deterministic):
      +3  longest-name suffix match
      -2  the match ends in a weak deictic (他/她/这/那…) → probably a pronoun
      +1  the residue before the name looks like a verb phrase (…地/…着/…了)
      -3  the residue ends as a bare noun phrase ("的…") → likely not a speaker
      +2  sentence-shape cue (骑士/少女/男子/…)
      +1  surface is the canonical name
    """
    clause = chunk.strip("，,、；;：: \n\t")
    if not clause:
        return None
    clause = re.split(r"[，,、；;：:]", clause)[-1].strip()
    if not clause:
        return None
    hit = _longest_suffix_name(clause, table)
    score = 0.0
    if hit:
        label, surface = hit
        score += 3.0
        if surface[-1] in WEAK_SUFFIX:
            score -= 2.0
        if surface == label:
            score += 1.0
        residue = clause[: -len(surface)]
        if residue:
            if residue.endswith(("地", "着", "了", "得")):
                score += 1.0
            elif residue.endswith("的") or SENTENCE_SHAPE.search(residue):
                score -= 3.0
        if score < 2.0:
            return None
        return label, surface, min(0.95, 0.55 + 0.1 * score)
    if not allow_surface:
        return None
    if CLAUSE_ACCEPT_SHAPE.search(clause) and len(clause) <= 8:
        surface = CLAUSE_ACCEPT_SHAPE.search(clause).group(0)
        return surface, surface, 0.45
    return None


# ─────────────────────────── text structure ───────────────────────────


def read_novel(volume: int) -> list[str]:
    path = ROOT / "data" / ("novel.txt" if volume == 1 else f"volume{volume}/novel.txt")
    return path.read_text(encoding="utf-8-sig").splitlines()


def quote_occurrences(lines: list[str]) -> list[dict]:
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


def prose_units(lines: list[str]) -> list[dict]:
    """Narrative blocks.  Lines join until a sentence-ending char is reached."""
    units: list[dict] = []
    buf: list[str] = []
    buf_lines: list[int] = []
    for line_no, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if not stripped:
            if buf:
                units.append({"text": "".join(buf), "lines": buf_lines})
                buf, buf_lines = [], []
            continue
        buf.append(stripped)
        buf_lines.append(line_no)
        if stripped[-1] in SENT_END:
            units.append({"text": "".join(buf), "lines": buf_lines})
            buf, buf_lines = [], []
    if buf:
        units.append({"text": "".join(buf), "lines": buf_lines})
    return units


# ─────────────────────────── pass 1: prose attribution ───────────────────────────


def attribute_prose(units: list[dict], table: AliasTable) -> list[dict]:
    """For each narrative unit, find "who speaks" and where.

    Two patterns:
      P1  "<clause>「」..."      speaker named immediately before the quote
      P2  "<clause><verb>"      nearest attribution verb; its clause names the speaker
    """
    out: list[dict] = []
    for unit in units:
        text = unit["text"]
        hits = table.find(text)
        if not hits:
            continue
        names_by_pos = {pos: (end, label, surface) for pos, end, label, surface in hits}
        found: list[dict] = []

        # P1: speech-embedded quotes
        for m in re.finditer(r"[^。！？!?…\n]{0,45}?[」]?\s*[」]?[：:]?\s*「", text):
            window_start = max(0, m.start() - 42)
            window = text[window_start:m.start()]
            clause = re.split(r"[，,、；;：:。！？!?…]", window)[-1]
            cand = resolve_speaker_chunk(clause, table)
            if cand:
                found.append(
                    {"char": cand[0], "surface": cand[1], "conf": cand[2] * 0.95,
                     "kind": "prose_speech", "pos": m.start()}
                )
                continue
            near = [h for h in hits if window_start <= h[0] <= m.start()]
            if near:
                pos, end, label, surface = near[-1]
                residue = text[end:m.start()].strip("，,、；;：: ")
                if len(residue) <= 8:
                    found.append({"char": label, "surface": surface, "conf": 0.6,
                                  "kind": "prose_near", "pos": pos})

        # P2: "X … 说道"
        for m in ATTR_SENT.finditer(text):
            chunk = m.group("chunk")
            clause = re.split(r"[，,、；;：:]", chunk)[-1]
            cand = resolve_speaker_chunk(clause, table)
            if not cand:
                cand = resolve_speaker_chunk(chunk, table)
            if cand:
                found.append(
                    {"char": cand[0], "surface": cand[1], "conf": cand[2] * 0.8,
                     "kind": "prose_verb", "pos": m.start()}
                )
        if found:
            out.append({"lines": unit["lines"], "text": text, "speakers": found})
    return out


# ─────────────────────────── pass 2: quote cues ───────────────────────────


def _clause_before(lines: list[str], line_idx: int, end_col: int) -> str:
    """Clause immediately preceding a quote on the same line."""
    line = lines[line_idx]
    before = line[:end_col]
    return re.split(r"[，,、；;：:]", before)[-1]


def quote_cues(
    recs: list[dict], lines: list[str], table: AliasTable, prose: list[dict]
) -> dict[int, dict]:
    """Direct-adjacency cues for every quote."""
    prose_by_line: dict[int, list[dict]] = defaultdict(list)
    for unit in prose:
        for ln in unit["lines"]:
            prose_by_line[ln].extend(unit["speakers"])
    cue_by_line: dict[int, list[dict]] = defaultdict(list)
    for rec in recs:
        cue_by_line[rec["line"]].append(rec)

    out: dict[int, dict] = {}
    for rec in recs:
        ln = rec["line"]
        idx = ln - 1
        line = lines[idx]
        cues: list[dict] = []

        # tail on the same line: 「引语」X对Y说
        tail = line[rec["end"]:]
        if tail.strip():
            m = ADDRESS_AFTER.match(tail)
            if m:
                second = _longest_suffix_name(m.group("b"), table)
                first = _longest_suffix_name(m.group("a"), table)
                if second:
                    cues.append({"char": second[0], "source": "tail", "conf": 0.9,
                                 "line": ln, "surface": second[1]})
                if first:
                    cues.append({"char": first[0], "source": "addressee", "conf": 0.4,
                                 "line": ln, "surface": first[1]})
            else:
                m = re.match(r"^\s*([^「」。！？]{0,20}?)" + _VERB, tail)
                if m:
                    cand = resolve_speaker_chunk(m.group(1), table)
                    if cand:
                        cues.append({"char": cand[0], "source": "tail", "conf": cand[2],
                                     "line": ln, "surface": cand[1]})

        # left clause on the same line: 赫萝一边说，一边「…」
        if rec["start"] > 0:
            clause = _clause_before(lines, idx, rec["start"])
            cand = resolve_speaker_chunk(clause, table)
            if cand:
                cues.append({"char": cand[0], "source": "left", "conf": cand[2] * 0.9,
                             "line": ln, "surface": cand[1]})

        # previous narrative unit (the text right before the quote line)
        prev_idx = idx - 1
        if prev_idx >= 0 and "「" not in lines[prev_idx]:
            for sp in prose_by_line.get(prev_idx, []):
                conf = 0.55 if sp["kind"] == "prose_verb" else 0.6
                if abs(sp["pos"] - 0) == 0:
                    pass
                cues.append({"char": sp["char"], "source": "prev", "conf": conf,
                             "line": prev_idx + 1, "surface": sp["surface"]})
            # a bare name at the end of the previous line
            prev = lines[prev_idx].strip()
            cand = resolve_speaker_chunk(re.split(r"[，,、；;：:。]", prev)[-1], table)
            if cand:
                cues.append({"char": cand[0], "source": "prev", "conf": cand[2] * 0.85,
                             "line": prev_idx + 1, "surface": cand[1]})

        # next narrative unit (paragraph that opens with the speaker)
        nxt_idx = idx + 1
        if nxt_idx < len(lines) and "「" not in lines[nxt_idx]:
            for sp in prose_by_line.get(nxt_idx, []):
                cues.append({"char": sp["char"], "source": "next",
                             "conf": 0.5 if sp["kind"] == "prose_verb" else 0.55,
                             "line": nxt_idx + 1, "surface": sp["surface"]})
            nxt = lines[nxt_idx].strip()
            head = re.split(r"[，,、；;：:。]", nxt)[0]
            cand = resolve_speaker_chunk(head, table)
            if cand:
                cues.append({"char": cand[0], "source": "next", "conf": cand[2] * 0.8,
                             "line": nxt_idx + 1, "surface": cand[1]})

        out[rec["d"]] = {"cues": cues}

    # two adjacent quote lines: "「A」\n「B」" – the second is often the reply.
    # Handled in the queue pass, not here.
    return out


# ─────────────────────────── run / queue ───────────────────────────


def build_runs(recs: list[dict], lines: list[str], max_narration: int = 2) -> list[list[int]]:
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


def queue_pass(
    recs: list[dict], labels: dict[int, Label], runs: list[list[int]], table: AliasTable
) -> int:
    """ABAB exchange prior.

    Within a run, the direct cues give the two participants and their phases.
    Bare quotes in between take the alternating label.  Only applied when the
    run really is two-party (>=2 direct cues, exactly 2 distinct speakers).
    Returns how many labels were filled.
    """
    filled = 0
    for run in runs:
        direct = {d: labels[d] for d in run if d in labels and labels[d].direct}
        speakers = {lab.speaker for lab in direct.values()}
        if len(speakers) != 2 or len(direct) < 2:
            continue
        a, b = sorted(speakers)
        # infer the phase from each direct cue using its position in the run
        votes = Counter()
        for position, d in enumerate(run):
            lab = direct.get(d)
            if not lab:
                continue
            expect_a = (position % 2 == 0)
            if (lab.speaker == a) == expect_a:
                votes[0] += 1
            else:
                votes[1] += 1
        if not votes:
            continue
        phase = votes.most_common(1)[0][0]
        # require a clear majority, otherwise the alternation model is a guess
        total = sum(votes.values())
        if votes.most_common(1)[0][1] < 0.75 * total:
            continue
        for position, d in enumerate(run):
            if d in direct:
                continue
            speaker = a if (position % 2 == 0) == (phase == 0) else b
            base = labels.get(d)
            if base and base.speaker and base.confidence >= 0.6:
                continue
            evidence = min(direct.values(), key=lambda x: abs(x.d - d))
            labels[d] = Label(
                d=d,
                line=recs[d - 1]["line"],
                quote=recs[d - 1]["quote"],
                speaker=speaker,
                source="queue",
                confidence=0.5,
                evidence_line=evidence.line,
                note="ABAB alternation",
            )
            filled += 1
    return filled


# ─────────────────────────── graph ───────────────────────────


@dataclass
class Graph:
    volume: int
    name_source: str
    characters: list[str]
    labels: dict[int, Label]
    scenes: list[dict]
    relations: dict[str, dict[str, float]]
    cue_stats: Counter
    source_stats: Counter
    recs: list[dict]

    def to_relations_json(self) -> dict:
        return {
            "volume": self.volume,
            "name_source": self.name_source,
            "characters": self.characters,
            "relations": self.relations,
            "scenes": [
                {
                    "scene_index": s["scene_index"],
                    "scene_id": s["scene_id"],
                    "d_start": s["d_start"],
                    "d_end": s["d_end"],
                    "participants": s["participants"],
                }
                for s in self.scenes
            ],
            "source_stats": dict(self.source_stats),
            "cue_stats": dict(self.cue_stats),
        }


def scene_ranges(lines: list[str], recs: list[dict], max_turns: int = 40) -> list[dict]:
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


def build(volume: int, name_source: str = "registry", max_narration: int = 2) -> Graph:
    lines = read_novel(volume)
    table = load_aliases(volume, name_source)
    recs = quote_occurrences(lines)
    units = prose_units(lines)
    prose = attribute_prose(units, table)
    cues = quote_cues(recs, lines, table, prose)
    runs = build_runs(recs, lines, max_narration=max_narration)

    labels: dict[int, Label] = {}
    cue_stats: Counter = Counter()
    for rec in recs:
        d = rec["d"]
        item = cues.get(d, {"cues": []})
        usable = [c for c in item["cues"] if c.get("source") != "addressee"]
        for c in usable:
            cue_stats[c["source"]] += 1
        if not usable:
            continue
        # strongest cue wins; ties go to the earliest line (closest context)
        best = max(usable, key=lambda c: (c["conf"], -abs(c["line"] - rec["line"])))
        labels[d] = Label(
            d=d,
            line=rec["line"],
            quote=rec["quote"],
            speaker=best["char"],
            source=best["source"],
            confidence=best["conf"],
            evidence_line=best["line"],
            note=best.get("surface", ""),
        )

    queue_pass(recs, labels, runs, table)

    scenes = scene_ranges(lines, recs)
    scene_rows: list[dict] = []
    for idx, scene in enumerate(scenes):
        counts: Counter = Counter()
        for d in range(scene["d_start"], scene["d_end"] + 1):
            lab = labels.get(d)
            if lab:
                counts[lab.speaker] += 3 if lab.direct else 1
        for probe in range(scene["raw_start"], min(scene["raw_end"], len(lines)) + 1):
            for _, _, label, _ in table.find(lines[probe - 1]):
                counts[label] += 1
        scene_rows.append(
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

    relations: dict[str, dict[str, float]] = {}
    co: dict[str, Counter] = defaultdict(Counter)
    for scene in scene_rows:
        people = [p for p in scene["participants"]]
        for a in people:
            for b in people:
                if a != b:
                    co[a][b] += 1
    for a, partners in co.items():
        total = sum(partners.values()) or 1
        relations[a] = {
            b: round(n / total, 4)
            for b, n in sorted(partners.items(), key=lambda kv: -kv[1])
        }

    source_stats = Counter(lab.source for lab in labels.values())
    return Graph(
        volume=volume,
        name_source=name_source,
        characters=sorted(table.entries),
        labels=labels,
        scenes=scene_rows,
        relations=relations,
        cue_stats=cue_stats,
        source_stats=source_stats,
        recs=recs,
    )


__all__ = [
    "AliasTable",
    "Graph",
    "Label",
    "NAME_SOURCES",
    "attribute_prose",
    "build",
    "build_runs",
    "load_aliases",
    "prose_units",
    "quote_cues",
    "quote_occurrences",
    "queue_pass",
    "read_novel",
    "resolve_speaker_chunk",
    "scene_ranges",
]
