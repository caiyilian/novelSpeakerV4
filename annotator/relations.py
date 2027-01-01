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
# Longest first: re alternation is first-match, not longest-match.
CLAUSE_ACCEPT_SHAPE = re.compile(
    r"(?:年轻旅行商人|米隆商行行长|旅行商人|年轻商人|大人|少年|老汉|士兵|"
    r"骑士|女子|女孩|少女|女生|男子|男人|男孩|少年|老人|老翁|旅人|行人|女人|"
    r"大汉|众人|人们|人群|商人|农夫|村民|民众|手下|卫兵?|兵士|老板|店主|仆人|"
    r"侍从|大叔|大爷|大妈|孩子|小孩|家伙|青年|年轻人|中年人|姑娘|妇人|店主|"
    r"姑娘|少爷|小姐)"
)
# Endings that make a bare noun phrase an *object* rather than a speaker subject.
OBJECT_TAIL = ("的", "着", "了")
SPEECH_TAIL_VERB = re.compile(
    r"(?:说道|说着|说|问道|问着|问|答道|答|回道|回答着|回答|应道|回应|喊道|喊|叫道|叫|"
    r"念着|念道|吼|笑道|笑着说|苦笑着|笑|骂道|骂|叹道|叹|嘀咕|喃喃|咕哝|"
    r"开口|补充|插嘴|抗议|抱怨|附和|宣称|宣布|解释|催促|命令|要求|嘟囔|"
    r"承认|否认|表示|强调|提醒|警告|指出|说明|建议|反问|追问|嚷|吆喝|招呼)$"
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

    Deterministic scoring:
      +3  longest-name suffix match
      -2  the match ends in a weak deictic (他/她/这/那…) → probably a pronoun
      +1  the residue before the name looks like a verb phrase (…地/…着/…了)
      -3  the residue ends as a bare noun phrase ("的…") → likely not a speaker
      +2  sentence-shape cue (骑士/少女/男子/…)
      +1  surface is the canonical name
    Bare nouns (no known name) additionally require a speech verb or an
    attribution carrier (的) to count as a speaker.
    """
    clause = chunk.strip("，,、；;：: \n\t")
    if not clause:
        return None
    clause = re.split(r"[，,、；;：:]", clause)[-1].strip()
    if not clause:
        return None
    return _score_clause(clause, table, allow_surface=allow_surface)


def _score_clause(
    clause: str, table: AliasTable, *, allow_surface: bool = True
) -> tuple[str, str, float] | None:
    # 1) A name followed by an attribution verb is the subject, even with
    #    other words in between ("罗伦斯一边说", "赫萝冷笑着说", "骑士说道").
    if SPEECH_TAIL_VERB.search(clause):
        for pos, end, label, surface in table.find(clause):
            residue = clause[end:]
            if residue.endswith("的"):
                continue
            if len(residue) <= 12:
                return label, surface, 0.90 if surface == label else 0.75
    hit = _longest_suffix_name(clause, table)
    if not hit:
        # Name at the head of the clause but not as the terminal word:
        #   "罗伦斯朝…的农夫打招呼"  (subject, object of the verb = someone else)
        for pos, end, label, surface in table.find(clause):
            if pos > 2 or clause[end:].endswith("的"):
                continue
            if len(clause) - end > 16:
                continue
            residue = clause[end:]
            penalty = -1.0 if re.search(r"(?:朝|向|把|被|给|让|对|跟|和|与|在|从)", residue) else 0.0
            conf = max(0.25, 0.7 + penalty)
            return label, surface, conf
    if hit:
        label, surface = hit
        score = 3.0
        if surface[-1] in WEAK_SUFFIX:
            score -= 2.0
        if surface == label:
            score += 1.0
        residue = clause[: -len(surface)]
        if residue.endswith(("地", "着", "了", "得")):
            score += 1.0
        elif residue:
            # the name is not the subject: "罗伦斯的侧脸" / "骑士骄傲地挺起..."
            if residue.endswith("的") or SENTENCE_SHAPE.search(residue):
                score -= 3.0
            else:
                score -= 1.5
        # A name followed by an attribution verb is the subject even if other
        # words sit in between ("罗伦斯一边说", "赫萝冷笑着说").
        if SPEECH_TAIL_VERB.search(clause):
            score += 1.5
        if score < 2.0:
            return None
        return label, surface, min(0.95, 0.55 + 0.1 * score)
    if not allow_surface:
        return None
    # Surface-only: "女孩懒洋洋地说着" / "年轻骑士说道" / "农夫...说道"
    carry = (
        SPEECH_TAIL_VERB.search(clause)
        or "的" in clause[-3:]
        or clause.endswith("回答")
        or clause.endswith("声音")
        or re.search(r"(?:说道|说|问道|回答|喊|叫|念|开口)$", clause)
    )
    if not carry:
        return None
    m = CLAUSE_ACCEPT_SHAPE.search(clause)
    if not m:
        return None
    surface = m.group(0)
    return surface, surface, 0.45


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
    """For each narrative unit, find "who speaks" and *where in the unit*.

    Two patterns:
      P1  "<clause>「」..."      speaker named in the speech-verb clause that
                                introduces an embedded quote ("罗伦斯开口说：「」")
      P2  "<clause><verb>"      the attribution verb sits in the unit's *last*
                                clause ("女孩懒洋洋地说着").  Requiring the last
                                clause rejects relative clauses such as
                                "罗伦斯喃喃念着骑士说的话".

    Each unit keeps ``speakers`` with a character offset so the quote-level pass
    can tell whether the hint leads into the quote or trails behind it.
    """
    out: list[dict] = []
    for unit in units:
        text = unit["text"]
        found: list[dict] = []

        # P1: speech-embedded quotes — only when a real speech verb precedes it
        for m in re.finditer(r"「", text):
            window = text[max(0, m.start() - 42):m.start()]
            clause = re.split(r"[，,、；;：:。！？!?…]", window)[-1]
            if not SPEECH_TAIL_VERB.search(clause.strip()):
                continue
            cand = resolve_speaker_chunk(clause, table)
            if cand:
                found.append(
                    {"char": cand[0], "surface": cand[1], "conf": cand[2] * 0.95,
                     "kind": "prose_speech", "pos": m.start()}
                )

        # P2: the final clause carries the attribution verb
        for sentence in re.split(r"[。！？!?…\n]", text):
            if not sentence.strip():
                continue
            clauses = re.split(r"[，,、；;：:]", sentence)
            last = clauses[-1]
            if not SPEECH_TAIL_VERB.search(last):
                continue
            cand = resolve_speaker_chunk(last, table)
            if not cand:
                continue
            is_named = cand[1] in table.all_forms() and cand[0] == cand[1]
            found.append(
                {"char": cand[0], "surface": cand[1],
                 "conf": 0.75 if is_named else 0.5,
                 "kind": "prose_verb", "pos": text.find(sentence),
                 "colon": sentence.rstrip().endswith(("：", ":"))}
            )

        if not found:
            continue
        counts: Counter = Counter(f["char"] for f in found)
        if len(counts) > 1:
            top, top_n = counts.most_common(1)[0]
            if top_n <= max(counts.values()):
                # conflicting speakers in one paragraph: drop, not guess
                continue
        out.append({"lines": unit["lines"], "text": text, "speakers": found})
    return out


# ─────────────────────────── pass 2: quote cues ───────────────────────────


def _clause_before(lines: list[str], line_idx: int, end_col: int) -> str:
    """Clause immediately preceding a quote on the same line."""
    line = lines[line_idx]
    before = line[:end_col]
    return re.split(r"[，,、；;：:]", before)[-1]


def split_displays(lines: list[str], recs: list[dict]) -> list[dict]:
    """Group quotes into *displays*: blocks separated by narrative prose.

    A display is the set of quote lines that sit back to back (no narrative
    line between them).  Inside a display, nothing in the text says who speaks
    each turn — only alternation can help.  Across displays, the surrounding
    prose does.
    """
    displays: list[dict] = []
    cur: list[dict] = []
    prev_line = None
    for rec in recs:
        if cur and prev_line is not None and rec["line"] > prev_line + 1:
            gap_is_prose = any(
                lines[k - 1].strip() and "「" not in lines[k - 1]
                for k in range(prev_line + 1, rec["line"])
            )
            if gap_is_prose:
                displays.append({"quotes": cur})
                cur = []
        cur.append(rec)
        prev_line = rec["line"]
    if cur:
        displays.append({"quotes": cur})
    for idx, display in enumerate(displays):
        display["display_index"] = idx
        display["d_start"] = display["quotes"][0]["d"]
        display["d_end"] = display["quotes"][-1]["d"]
        display["line_start"] = display["quotes"][0]["line"]
        display["line_end"] = display["quotes"][-1]["line"]
    return displays


def _leading_name(
    text: str, table: AliasTable, *, bound_first_clause: bool = False
) -> tuple[str, str, float] | None:
    """Speaker when the paragraph *starts* with the speaking subject.

    The name must be the paragraph's subject: it is either the first clause,
    or it sits inside the first clause right before a speech verb
    ("女孩把狼嚎余音慢慢收回闭起的口中，压低下腭微笑着说").  A name that starts
    the paragraph but is the *object* of the sentence is rejected, and clause #0
    is not enough to prove subjecthood ("罗伦斯一边说，一边转向货台" opens the
    next narrator action, not the quote).
    """
    head = text.strip()
    if not head:
        return None
    clauses = re.split(r"[，,、；;：:。！？!?…]", head)
    # A paragraph that names its subject and then *mentions* the other party
    # ("罗伦斯从马车上走下…，正好看见叶勒…") does not attribute the quote: the
    # turn belongs to whoever was just spoken to.  Require clause #0 to be the
    # speaker's own action/speech, with no preposition introducing an object.
    first = clauses[0]
    if re.search(r"(?:看见|听到|发现|知道|觉得|认为|心想|猜测|推测)", first):
        return None
    if bound_first_clause:
        cand = resolve_speaker_chunk(first, table)
        if cand and not re.search(r"(?:朝|向|对|把|和|与|跟)", first):
            return cand
        return None
    # subject inside the first clause, before a speech verb
    if SPEECH_TAIL_VERB.search(first):
        cand = resolve_speaker_chunk(first, table)
        if cand:
            return cand
    cand = resolve_speaker_chunk(first, table)
    if cand and not re.search(r"(?:朝|向|对|把|和|与|跟)", first):
        return cand
    # "女孩的回答让罗伦斯感到意外" / "女孩的声音..."
    m = re.match(
        r"^\s*(?P<n>[\u4e00-\u9fff]{1,6}?)(?:的回答|的发言|的声音|的话|的疑问|的嘟囔)", head
    )
    if m:
        hit = _longest_suffix_name(m.group("n"), table)
        if hit:
            return hit[0], hit[1], 0.55
        m2 = CLAUSE_ACCEPT_SHAPE.search(m.group("n"))
        if m2:
            return m2.group(0), m2.group(0), 0.45
    return None


def _opens_with_speaker(text: str, table: AliasTable) -> bool:
    """Does this paragraph begin by naming whoever is acting/speaking?

    Used to decide whether a preceding paragraph can attribute the *following*
    quote.  Paragraphs that open with an action that merely *mentions* a name
    ("罗伦斯一边说，一边转向货台") hand the turn to the other party.
    """
    head = text.strip()
    if not head:
        return False
    first = re.split(r"[，,、；;：:。！？!?…]", head)[0]
    for pos, end, label, surface in table.find(first):
        if pos > 2:
            return False
        return True
    return False


def quote_cues(
    recs: list[dict],
    lines: list[str],
    table: AliasTable,
    prose: list[dict],
    displays: list[dict],
) -> dict[int, dict]:
    """Direct-adjacency cues for every quote.

    Sources, strongest first
      tail     「引语」X对Y说      (rare in this corpus: 2 lines / vol)
      left     <clause>「引语」     same line, clause carries a speech verb
      prev     the quote opens the first line of a paragraph whose *speaker*
               cue trails at the end ("\\n「…」\\n罗伦斯苦笑着说")
      next     the quote is a standalone line / ends a paragraph and the next
               paragraph opens by naming the speaker ("「…」\\n女孩说。")
      addressee  recorded but never used as the speaker
    """
    prose_by_line: dict[int, list[dict]] = defaultdict(list)
    for unit in prose:
        for ln in unit["lines"]:
            prose_by_line[ln].extend(unit["speakers"])
    quote_lines = {rec["line"] for rec in recs}
    display_of = {}
    for display in displays:
        for d in range(display["d_start"], display["d_end"] + 1):
            display_of[d] = display

    out: dict[int, dict] = {}
    for rec in recs:
        d = rec["d"]
        ln = rec["line"]
        idx = ln - 1
        line = lines[idx]
        cues: list[dict] = []
        display = display_of[d]

        # tail on the same line: 「引语」X对Y说 / 「引语」罗伦斯苦笑着说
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
                cand = resolve_speaker_chunk(tail, table)
                if cand:
                    cues.append({"char": cand[0], "source": "tail", "conf": cand[2],
                                 "line": ln, "surface": cand[1]})

        # left clause on the same line
        if rec["start"] > 0 and "「" not in line[:rec["start"]]:
            clause = _clause_before(lines, idx, rec["start"])
            if SPEECH_TAIL_VERB.search(clause):
                cand = resolve_speaker_chunk(clause, table)
                if cand:
                    cues.append({"char": cand[0], "source": "left", "conf": cand[2] * 0.9,
                                 "line": ln, "surface": cand[1]})

        # ── prev: the quote continues a paragraph that names the speaker in
        #    its own clause ("赫萝…开口说：").  Action paragraphs that merely
        #    name someone ("罗伦斯朝…的农夫打招呼") hand the turn to the other
        #    party and are already filtered by attribute_prose.
        if ln == display["line_start"]:
            prev_idx = idx - 1
            if prev_idx >= 0 and lines[prev_idx].strip() and "「" not in lines[prev_idx]:
                weight = 1.0 if _ends_with_colon(lines[prev_idx]) else 0.70
                for sp in prose_by_line.get(prev_idx, []):
                    if sp["kind"] != "prose_verb":
                        continue
                    cues.append({"char": sp["char"], "source": "prev",
                                 "conf": sp["conf"] * weight,
                                 "line": prev_idx + 1, "surface": sp["surface"]})

        # ── next: the quote is the paragraph's last block, next paragraph opens with the speaker
        ends_block = (
            has_narration_after(lines, ln)
            or ln == display["line_end"]
        )
        nxt_idx = idx + 1
        if (
            ends_block
            and nxt_idx < len(lines)
            and lines[nxt_idx].strip()
            and "「" not in lines[nxt_idx]
        ):
            nxt = lines[nxt_idx].strip()
            hit = _leading_name(nxt, table, bound_first_clause=True)
            turn_over = False
            if hit:
                cues.append({"char": hit[0], "source": "next", "conf": hit[2] * 0.8,
                             "line": nxt_idx + 1, "surface": hit[1]})
                turn_over = hit[2] < 0.4
            elif ln == display["line_end"]:
                # "赫萝说完后，缓慢地把..." — a speech verb inside clause #0
                for sp in prose_by_line.get(nxt_idx, []):
                    if sp["kind"] != "prose_verb":
                        continue
                    cues.append({"char": sp["char"], "source": "next",
                                 "conf": sp["conf"] * 0.55,
                                 "line": nxt_idx + 1, "surface": sp["surface"]})
                    turn_over = True
            nxt2_idx = nxt_idx + 1
            if (
                turn_over
                and nxt2_idx < len(lines)
                and lines[nxt2_idx].strip()
                and "「" not in lines[nxt2_idx]
            ):
                hit2 = _leading_name(lines[nxt2_idx].strip(), table, bound_first_clause=True)
                if hit2:
                    cues.append({"char": hit2[0], "source": "next2", "conf": hit2[2] * 0.6,
                                 "line": nxt2_idx + 1, "surface": hit2[1]})

        out[d] = {"cues": cues, "display_index": display["display_index"],
                  "position_in_display": d - display["d_start"]}

    return out


def has_narration_after(lines: list[str], line_no: int) -> bool:
    """True when the same line carries prose after its last quote."""
    text = lines[line_no - 1]
    closer = text.rfind("」")
    if closer < 0:
        return False
    return bool(text[closer + 1:].strip())


def _ends_with_colon(text: str) -> bool:
    return text.rstrip().endswith(("：", ":"))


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
    recs: list[dict],
    labels: dict[int, Label],
    displays: list[dict],
    table: AliasTable,
    *,
    allow_new_pair: bool = True,
) -> int:
    """Alternate inside a *display*.

    A display is a block of back-to-back quote lines with no narration in
    between; inside it the text names nobody, so alternation is the only
    available model.  Two participants come from:
      * the direct cues at the display's edges (default), or
      * (``allow_new_pair``) the two most recent distinct speakers in the last
        6 turns — the usual case for a long two-person exchange whose opening
        lines were a bare display ("「喂！」「…」").
    The phase is voted by the direct cues; a clear majority is required, and a
    display longer than ``MAX_ALTERNATION`` turns is skipped (long monologues).
    """
    filled = 0
    recent: list[str] = []
    for display in displays:
        ds = list(range(display["d_start"], display["d_end"] + 1))
        if len(ds) < 2:
            continue
        direct = {d: labels[d] for d in ds if d in labels and labels[d].direct}
        a = b = None
        if allow_new_pair:
            pool = list(recent[-6:])
            if len(set(pool)) >= 2:
                ordered = [p for p in dict.fromkeys(pool)]
                a, b = ordered[0], ordered[1]
        if a is None:
            speakers = list(dict.fromkeys(lab.speaker for lab in direct.values()))
            if len(speakers) != 2 or len(direct) < 2:
                continue
            a, b = sorted(speakers)
        votes = Counter()
        for position, d in enumerate(ds):
            lab = direct.get(d)
            if not lab:
                continue
            expect_a = position % 2 == 0
            votes[0 if (lab.speaker == a) == expect_a else 1] += 1
        if votes:
            total = sum(votes.values())
            winner, wn = votes.most_common(1)[0]
            if wn < 0.75 * total:
                continue
            phase = winner
        elif allow_new_pair:
            phase = 0
        else:
            continue
        for position, d in enumerate(ds):
            speaker = a if (position % 2 == 0) == (phase == 0) else b
            if d in direct:
                recent.append(direct[d].speaker)
                continue
            labels[d] = Label(
                d=d,
                line=recs[d - 1]["line"],
                quote=recs[d - 1]["quote"],
                speaker=speaker,
                source="queue",
                confidence=0.5,
                evidence_line=min((lab.line for lab in direct.values()), default=0),
                note="ABAB in display",
            )
            recent.append(speaker)
            filled += 1
        for lab in direct.values():
            if lab.speaker not in recent[-2:]:
                recent.append(lab.speaker)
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


def build(
    volume: int,
    name_source: str = "registry",
    *,
    allow_new_pair: bool = True,
    max_display: int = 40,
) -> Graph:
    lines = read_novel(volume)
    table = load_aliases(volume, name_source)
    recs = quote_occurrences(lines)
    units = prose_units(lines)
    prose = attribute_prose(units, table)
    displays = split_displays(lines, recs)
    cues = quote_cues(recs, lines, table, prose, displays)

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
        # strongest cue wins; ties go to the cue on the closest line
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

    queue_pass(
        recs, labels, [d for d in displays if d["d_end"] - d["d_start"] + 1 <= max_display],
        table, allow_new_pair=allow_new_pair,
    )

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
