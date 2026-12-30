"""Meta-language guard: a short quote being *talked about* is not a person's speech.

The arbitration prompt rightly prefers attributable subjects, but that rule
must not swallow quoted material.  Contexts such as `听到「X」这句话` or
`「X」这两个字` make X a linguistic object, not an utterance.
"""
from __future__ import annotations

import re

META_RE = re.compile(
    r"这句|这句话|两个字|三个字|这个词|这个字|这个称呼|所谓|一句|写着|暗号|问到|提到|"
    r"称为|叫做|称作|名为|名叫|字眼|名词|说的是|意思是|口中的"
)


def is_meta(quote: str, line: int, lines: list[str], window: int = 3) -> bool:
    body = quote.strip("「」")
    if len(body) > 12:
        return False
    lo, hi = max(1, line - window), min(len(lines), line + window)
    return bool(META_RE.search("\n".join(lines[k - 1] for k in range(lo, hi + 1))))
