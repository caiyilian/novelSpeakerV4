"""Guards for quotes that are not a person's speech.

Two failure modes seen in practice:
  1. meta-language — the quote is a word/saying being *talked about*
     (`以「X」来形容`, `所谓「X」`, `听到「X」这句话`);
  2. sound effects — `「咚」的一声坐了下来` is not an utterance.

**The marker must be in the same clause as the quote.**  Measured on 7009
quotes: a bare `所谓` (也无所謂 = "doesn't matter"), `提到` (一提到…他就), `形容`
(困难来形容的事态) or `说法` elsewhere in the line are ordinary narration, and
using them as evidence demotes real dialogue to `无人称引语`.  So a match only
counts when the quote itself sits between the sentence boundary and the marker.
"""
from __future__ import annotations

import re

# Words that explicitly name a piece of language ("this sentence", "two chars").
EXPLICIT_RE = re.compile(
    r"这句|这句话|两个字|三个字|这个词|这个字|这个称呼|字眼|名词|暗号|引述|套语|"
    r"单字|词组|词语|用语"
)
# Verbs that *may* introduce quoted material, but only when they share a clause.
VERB_RE = re.compile(
    r"所谓|一句|写着|问到|提到|称为|叫做|称作|名为|名叫|说的是|意思是|口中的|"
    r"形容|描述|主张|说法|口中"
)

SENT_BREAK = "。！？!?；;\n"
SOUND_RE = re.compile(r"^[咚唰锵啪哗砰吱嘎咔嗒轰沙啷叮哐噗嘶～~]{1,6}$")


def is_sound(quote: str) -> bool:
    return bool(SOUND_RE.match(quote.strip("「」").strip()))


def clause_of(line: str, pos: int) -> str:
    """The clause around character ``pos`` (bounded by sentence punctuation)."""
    lo = 0
    for i in range(pos - 1, -1, -1):
        if line[i] in SENT_BREAK:
            lo = i + 1
            break
    hi = len(line)
    for i in range(pos + 1, len(line)):
        if line[i] in SENT_BREAK:
            hi = i
            break
    return line[lo:hi]


def _quote_span(line: str) -> tuple[int, int] | None:
    """Every 「…」 span on the line (first is used for proximity tests)."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"「[^」]{0,14}」", line)]
    return spans[0] if spans else None


def quote_lines(text: str) -> list[str]:
    return re.findall(r"「[^」]{0,14}」", text)


def cued_on_line(line: str) -> bool:
    """True when this line frames the quote as a piece of language."""
    span = _quote_span(line)
    if not span:
        return False
    q_lo, q_hi = span
    # 1) sentence containing the quote must also contain an explicit marker,
    #    and that marker must lie OUTSIDE the quote (「无所谓」 contains 所谓!)
    for m in EXPLICIT_RE.finditer(clause_of(line, q_lo)):
        if m.start() < q_lo or m.end() > q_hi:
            return True
    # 2) verb markers only count when they sit right next to the quote
    for m in VERB_RE.finditer(line):
        if q_lo <= m.start() < q_hi:
            continue
        gap = min(abs(m.start() - q_hi), abs(q_lo - m.end()))
        if gap <= 12:
            return True
    return False


def is_meta(quote: str, line: int, lines: list[str], window: int = 1) -> bool:
    """Is THIS quote being talked about (not just co-located with a marker)?

    A line may carry two quotes; only the one that is framed by the marker
    counts.  That distinction is what separates
    「…仿佛下一秒钟就会进入梦乡的朦胧声音说：」/「只要汝能够回来就好了……」
    (marker belongs to the *other* quote) from a real meta-quote.
    """
    body = quote.strip("「」")
    if is_sound(quote):
        return True
    if len(body) > 14:
        return False
    for k in range(max(1, line - window), min(len(lines), line + window) + 1):
        text = lines[k - 1]
        quoted = quote_lines(text)
        others = [q for q in quoted if q != quote]
        if others:
            # the marker on this line is explained by a *different* quote
            # (e.g. 「…朦胧声音说：」/「只要汝能够回来就好了……」)
            continue
        if cued_on_line(text) or _bare_explicit(text):
            return True
    return False


def _bare_explicit(line: str) -> bool:
    """Explicit markers only count when they frame a quote ON THIS LINE.

    A `这句话` on an adjacent line belongs to a *different* quote: vol4 D602 is
    「只要能够看到记录，什么都好」 whose own line has no marker, while the line
    above ends another quote with 「…』这句话挂在嘴边」.
    """
    if not _quote_span(line):
        return False
    return bool(re.search(r"这句|这句话|这个称呼|这个字|字眼", line))
