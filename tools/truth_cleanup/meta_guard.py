"""Guards for quotes that are not a person's speech.

Two failure modes seen in practice:
  1. meta-language — the quote is a word/saying being *talked about*
     (`以「X」来形容`, `所谓「X」`, `听到「X」这句话`);
  2. sound effects — `「咚」的一声坐了下来` is not an utterance.

Both must beat the "attributable subject nearby" rule.  The meta markers are
checked on the quote line and one line either side only: a `仿佛` three lines
away is ordinary narration, not evidence about this quote.
"""
from __future__ import annotations

import re

META_RE = re.compile(
    r"这句|这句话|两个字|三个字|这个词|这个字|这个称呼|所谓|一句|写着|暗号|问到|提到|"
    r"称为|叫做|称作|名为|名叫|字眼|名词|说的是|意思是|口中的|"
    r"形容|描述|引述|套语|主张|说法"
)

SOUND_RE = re.compile(r"^[咚唰锵啪哗砰吱嘎咔嗒轰沙啷叮哐噗嘶]{1,6}$")


def is_sound(quote: str) -> bool:
    return bool(SOUND_RE.match(quote.strip("「」").strip()))


def is_meta(quote: str, line: int, lines: list[str], window: int = 1) -> bool:
    body = quote.strip("「」")
    if is_sound(quote):
        return True
    if len(body) > 12:
        return False
    lo, hi = max(1, line - window), min(len(lines), line + window)
    return bool(META_RE.search("\n".join(lines[k - 1] for k in range(lo, hi + 1))))
